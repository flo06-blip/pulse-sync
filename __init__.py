# SPDX-License-Identifier: GPL-3.0-or-later
"""
Pulse Sync - anime n'importe quelle propriete Blender sur le rythme.

Entrees :
  - BPM   : grille rythmique (noire, croche, ...) avec decalage
  - Audio : analyse d'un fichier son (bande de frequences, seuil, ecart mini)

Liaisons : clic droit sur une propriete > "Utiliser dans Pulse Sync".
La propriete oscille entre Min et Max a chaque impact (Pulse), suit le
volume (Suivre) ou s'incremente a chaque impact (Escalier).
Tout est live dans le viewport, puis "Baker" ecrit de vraies keyframes.
"""

bl_info = {
    "name": "Pulse Sync",
    "author": "Florian",
    "version": (1, 2, 0),
    "blender": (4, 2, 0),
    "location": "Vue 3D > Sidebar (N) > Pulse Sync  |  Clic droit sur une propriete",
    "description": "Anime n'importe quelle propriete sur le BPM ou l'audio, puis bake en keyframes",
    "category": "Animation",
}

import math
import uuid

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList

# ---------------------------------------------------------------------------
# Caches (memoire Python, reconstruits depuis la scene si besoin)
# ---------------------------------------------------------------------------

_SIGNAL = {}   # uid -> {"amp": np.array, "flux": np.array, "fps": float}
_PROC = {}     # (uid, smoothing, token) -> {"amp", "flux"}
_HITS = {}     # cle de parametres -> np.array de frames
_DRAW_HANDLE = None

BANDS = {
    "FULL": (20.0, 20000.0),
    "LOW": (20.0, 150.0),
    "MID": (150.0, 2000.0),
    "HIGH": (2000.0, 20000.0),
}


def scene_fps(scene):
    return scene.render.fps / scene.render.fps_base


def _clear_memos():
    _PROC.clear()
    _HITS.clear()


def _redraw_all():
    wm = getattr(bpy.context, "window_manager", None)
    if not wm:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            area.tag_redraw()


# ---------------------------------------------------------------------------
# Analyse audio
# ---------------------------------------------------------------------------

def _load_wav(path):
    """Lecture WAV sans audaspace (secours)."""
    import wave
    with wave.open(path, "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        data = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        data = v.astype(np.float32) / float(1 << 23)
    else:
        data = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data.astype(np.float32), rate


def load_samples(path):
    """Retourne (mono float32, samplerate). Utilise audaspace (tous formats),
    ou une lecture WAV directe si audaspace n'est pas disponible."""
    full = bpy.path.abspath(path)
    try:
        import aud
    except ImportError:
        aud = None
    if aud is not None:
        snd = aud.Sound(full)
        rate = int(snd.specs[0])
        data = np.asarray(snd.data(), dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32), rate
    if full.lower().endswith(".wav"):
        return _load_wav(full)
    raise RuntimeError("Décodeur audio indisponible : convertis le fichier en WAV")


def compute_signals(samples, rate, fps, band):
    """Energie par frame (amp) + attaques (flux), normalisees entre 0 et 1."""
    spf = rate / fps
    n = int(len(samples) // spf)
    if n <= 1:
        raise RuntimeError("Fichier audio trop court")

    win = 2048
    while win < spf:
        win *= 2
    hann = np.hanning(win).astype(np.float32)
    half = win // 2
    pad = np.concatenate([np.zeros(half, np.float32), samples, np.zeros(win, np.float32)])
    starts = (np.arange(n) * spf).astype(np.int64)

    freqs = np.fft.rfftfreq(win, 1.0 / rate)
    lo, hi = BANDS.get(band, BANDS["FULL"])
    mask = (freqs >= lo) & (freqs < min(hi, rate / 2.0))
    if not mask.any():
        mask[:] = True

    ar = np.arange(win)
    amp = np.empty(n, np.float32)
    chunk = 256
    for c in range(0, n, chunk):
        st = starts[c:c + chunk]
        spec = np.abs(np.fft.rfft(pad[st[:, None] + ar] * hann, axis=1))[:, mask]
        amp[c:c + len(st)] = np.sqrt(np.mean(spec * spec, axis=1))

    ref = float(np.percentile(amp, 99.5)) or float(amp.max()) or 1.0
    amp = np.clip(amp / ref, 0.0, 1.0).astype(np.float32)

    flux = np.maximum(0.0, np.diff(amp, prepend=amp[:1]))
    fref = float(np.percentile(flux, 99.5)) or float(flux.max()) or 1.0
    flux = np.clip(flux / fref, 0.0, 1.0).astype(np.float32)
    return amp, flux


def detect_bpm(samples, rate):
    """Estimation du tempo par autocorrelation de l'enveloppe d'attaques.
    Retourne (bpm, decalage_en_secondes)."""
    hop = max(1, rate // 200)
    sr_env = rate / hop
    n = len(samples) // hop
    if n < 400:
        raise RuntimeError("Audio trop court pour detecter un BPM")
    e = np.sqrt(np.mean(samples[: n * hop].reshape(n, hop) ** 2, axis=1))
    le = np.log1p(e * 100.0)
    onset = np.maximum(0.0, np.diff(le, prepend=le[:1]))
    onset = onset - onset.mean()

    size = 1
    while size < 2 * n:
        size *= 2
    spec = np.fft.rfft(onset, size)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]

    lag_min = int(60.0 * sr_env / 180.0)
    lag_max = int(60.0 * sr_env / 70.0) + 1
    lags = np.arange(max(1, lag_min), min(lag_max, n // 2))
    score = ac[lags].copy()
    dbl = lags * 2
    ok = dbl < n
    score[ok] += 0.5 * ac[dbl[ok]]
    k = int(np.argmax(score))
    best = float(lags[k])
    if 0 < k < len(lags) - 1:  # interpolation parabolique
        a, b, c = score[k - 1], score[k], score[k + 1]
        den = a - 2 * b + c
        if den != 0:
            best += 0.5 * (a - c) / den
    bpm = 60.0 * sr_env / best

    # phase : decalage qui aligne le mieux la grille sur les attaques
    onset_pos = np.maximum(0.0, onset)
    count = int((n - 1) / best)
    best_p, best_s = 0, -1.0
    for p in range(int(best)):
        idx = (p + np.arange(count) * best).astype(np.int64)
        idx = idx[idx < n]
        s = float(onset_pos[idx].sum())
        if s > best_s:
            best_p, best_s = p, s
    return bpm, best_p / sr_env


def detect_hits(sig, thr, gap, mode):
    """Indices des impacts. LEVEL = passage du seuil, ONSET = pic d'attaque."""
    vals = sig.tolist() if hasattr(sig, "tolist") else list(sig)
    out = []
    last = -1e9
    n = len(vals)
    for i in range(n):
        v = vals[i]
        if v < thr or i - last < gap:
            continue
        if mode == "LEVEL":
            if i > 0 and vals[i - 1] >= thr:
                continue
        else:
            if (i > 0 and vals[i - 1] > v) or (i < n - 1 and vals[i + 1] > v):
                continue
        out.append(i)
        last = i
    return np.array(out, dtype=np.float64)


def smooth_release(sig, s):
    """Attaque instantanee, relachement progressif (s entre 0 et 1)."""
    if s <= 0.0:
        return sig
    out = np.empty_like(sig)
    prev = 0.0
    for i, v in enumerate(sig.tolist()):
        prev = v if v > prev * s else prev * s
        out[i] = prev
    return out


# ---------------------------------------------------------------------------
# Acces aux signaux / impacts
# ---------------------------------------------------------------------------

def store_signal(scene, inp, amp, flux, fps):
    _SIGNAL[inp.uid] = {"amp": amp, "flux": flux, "fps": fps}
    if "pulse_cache" not in scene:
        scene["pulse_cache"] = {}
    scene["pulse_cache"][inp.uid] = {
        "amp": amp.tolist(),
        "flux": flux.tolist(),
        "fps": float(fps),
    }
    _clear_memos()


def get_signal(scene, inp):
    sig = _SIGNAL.get(inp.uid)
    if sig is None:
        store = scene.get("pulse_cache")
        if store is not None and inp.uid in store:
            d = store[inp.uid]
            sig = {
                "amp": np.array(d["amp"].to_list(), np.float32),
                "flux": np.array(d["flux"].to_list(), np.float32),
                "fps": float(d.get("fps", 0.0)),
            }
            _SIGNAL[inp.uid] = sig
    if sig is None:
        return None
    if abs(sig["fps"] - scene_fps(scene)) > 1e-3:
        return None  # cadence modifiee : il faut reanalyser
    return sig


def get_proc(scene, inp):
    sig = get_signal(scene, inp)
    if sig is None:
        return None
    key = (inp.uid, round(inp.smoothing, 4), id(sig))
    p = _PROC.get(key)
    if p is None:
        p = {
            "amp": smooth_release(sig["amp"], inp.smoothing),
            "flux": sig["flux"],
        }
        if len(_PROC) > 64:
            _PROC.clear()
        _PROC[key] = p
    return p


def get_hits(scene, inp):
    fps = scene_fps(scene)
    if inp.kind == "BPM":
        key = ("BPM", inp.uid, inp.bpm, inp.subdivision, inp.start_frame,
               inp.offset, fps, scene.frame_start, scene.frame_end)
        h = _HITS.get(key)
        if h is None:
            period = fps * 60.0 / (inp.bpm * float(inp.subdivision))
            first = inp.start_frame + inp.offset
            end = scene.frame_end + 2 * period
            count = int((end - first) / period) + 1 if end > first else 0
            h = first + np.arange(max(0, count), dtype=np.float64) * period
            _HITS[key] = h
        return h

    proc = get_proc(scene, inp)
    if proc is None:
        return np.zeros(0)
    key = ("AUDIO", inp.uid, id(proc), inp.detect, round(inp.threshold, 4),
           round(inp.min_gap, 3), inp.start_frame, inp.offset)
    h = _HITS.get(key)
    if h is None:
        sig = proc["flux"] if inp.detect == "ONSET" else proc["amp"]
        h = detect_hits(sig, inp.threshold, inp.min_gap, inp.detect)
        h = h + inp.start_frame + inp.offset
        if len(_HITS) > 128:
            _HITS.clear()
        _HITS[key] = h
    return h


def follow_value(scene, inp, f):
    proc = get_proc(scene, inp)
    if proc is None:
        return 0.0
    amp = proc["amp"]
    x = f - inp.start_frame - inp.offset
    if x < 0 or x > len(amp) - 1:
        return 0.0
    i = int(x)
    t = x - i
    a = float(amp[i])
    b = float(amp[min(i + 1, len(amp) - 1)])
    return a + (b - a) * t


def pulse_env(hits, f, attack, decay, curve):
    if len(hits) == 0:
        return 0.0
    j = int(np.searchsorted(hits, f, side="right"))
    v = 0.0
    if j > 0:
        d = f - hits[j - 1]
        if decay <= 0.0:
            v = 1.0 if d < 1.0 else 0.0
        else:
            v = max(0.0, 1.0 - d / decay) ** curve
    if attack > 0.0 and j < len(hits):
        d = hits[j] - f
        if d < attack:
            t = 1.0 - d / attack
            v = max(v, t * t)
    return v


def step_count(hits, f, attack):
    j = int(np.searchsorted(hits, f, side="right"))
    c = float(j)
    if attack > 0.0 and j < len(hits):
        d = hits[j] - f
        if d < attack:
            t = 1.0 - d / attack
            c += t * t * (3.0 - 2.0 * t)
    return c


def mapping_value(scene, m, f):
    inp = scene.pulse_inputs.get(m.input_name)
    if inp is None:
        return None
    if m.mode == "STEP":
        e = step_count(get_hits(scene, inp), f, m.attack)
        return m.value_min + (m.value_max - m.value_min) * e
    if m.mode == "FOLLOW" and inp.kind == "AUDIO":
        e = follow_value(scene, inp, f)
    else:
        e = pulse_env(get_hits(scene, inp), f, m.attack, m.decay, m.curve)
    if m.invert:
        e = 1.0 - e
    return m.value_min + (m.value_max - m.value_min) * e


# ---------------------------------------------------------------------------
# Lecture / ecriture des proprietes ciblees
# ---------------------------------------------------------------------------

def split_path(path):
    """'nodes["A.b"].inputs[0].default_value' -> ('nodes["A.b"].inputs[0]', 'default_value')
       'modifiers["GN"]["Socket_2"]'          -> ('modifiers["GN"]', '["Socket_2"]')"""
    path = path.strip()
    if path.endswith("]"):
        depth, q = 0, None
        for i in range(len(path) - 1, -1, -1):
            c = path[i]
            if q:
                if c == q:
                    q = None
                continue
            if c in "\"'":
                q = c
            elif c == "]":
                depth += 1
            elif c == "[":
                depth -= 1
                if depth == 0:
                    sub = path[i:]
                    if len(sub) > 3 and sub[1] in "\"'":
                        return path[:i].rstrip("."), sub
                    break
    depth, q = 0, None
    for i in range(len(path) - 1, -1, -1):
        c = path[i]
        if q:
            if c == q:
                q = None
            continue
        if c in "\"'":
            q = c
        elif c == "]":
            depth += 1
        elif c == "[":
            depth -= 1
        elif c == "." and depth == 0:
            return path[:i], path[i + 1:]
    return "", path


def resolve(m):
    idb = m.target
    if idb is None:
        raise RuntimeError("Cible supprimee")
    parent, attr = split_path(m.data_path)
    owner = idb.path_resolve(parent) if parent else idb
    return owner, attr


def read_raw(owner, attr):
    if attr.startswith("["):
        return owner[attr[2:-2]]
    return getattr(owner, attr)


def set_raw(owner, attr, value):
    if attr.startswith("["):
        owner[attr[2:-2]] = value
    else:
        setattr(owner, attr, value)


def is_array(v):
    return hasattr(v, "__len__") and not isinstance(v, str)


def prop_type(owner, attr):
    if attr.startswith("["):
        return None
    rp = owner.bl_rna.properties.get(attr)
    return rp.type if rp else None


def cast(t, v, sample):
    if t == "BOOLEAN" or isinstance(sample, bool):
        return v >= 0.5
    if t == "INT" or isinstance(sample, int):
        return int(round(v))
    return float(v)


def write_value(m, v):
    try:
        owner, attr = resolve(m)
        cur = read_raw(owner, attr)
        t = prop_type(owner, attr)
        if is_array(cur):
            if 0 <= m.array_index < len(cur):
                cur[m.array_index] = cast(t, v, cur[m.array_index])
            elif m.array_index < 0:
                set_raw(owner, attr, [cast(t, v, c) for c in cur])
        else:
            set_raw(owner, attr, cast(t, v, cur))
    except Exception:
        pass


def snapshot(m):
    owner, attr = resolve(m)
    cur = read_raw(owner, attr)
    if is_array(cur):
        if m.array_index >= 0:
            return [float(cur[m.array_index])]
        return [float(c) for c in cur]
    return [float(cur)]


def restore(m):
    orig = m.get("orig")
    if orig is None:
        return
    orig = list(orig)
    try:
        owner, attr = resolve(m)
        cur = read_raw(owner, attr)
        t = prop_type(owner, attr)
        if is_array(cur):
            if m.array_index >= 0:
                cur[m.array_index] = cast(t, orig[0], cur[m.array_index])
            else:
                set_raw(owner, attr, [cast(t, o, c) for o, c in zip(orig, cur)])
        else:
            set_raw(owner, attr, cast(t, orig[0], cur))
    except Exception:
        pass


def embedded_owner(idb):
    """Arbre de noeuds embarque (materiau, world...) -> (ID proprietaire, prefixe)."""
    for coll in ("materials", "worlds", "lights", "textures", "linestyles", "scenes"):
        for o in getattr(bpy.data, coll, []):
            if getattr(o, "node_tree", None) == idb:
                return o, "node_tree"
    return None, None


def fcurves_of(id_data):
    ad = getattr(id_data, "animation_data", None)
    if not ad or not ad.action:
        return None
    act = ad.action
    try:
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        if cb is not None:
            return cb.fcurves
    except Exception:
        pass
    return getattr(act, "fcurves", None)


def apply_scene(scene):
    if scene is None or not hasattr(scene, "pulse_mappings"):
        return
    f = scene.frame_current_final
    for m in scene.pulse_mappings:
        if m.enabled and not m.baked:
            v = mapping_value(scene, m, f)
            if v is not None:
                write_value(m, v)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def _upd(self, context):
    apply_scene(context.scene)
    _redraw_all()


def _upd_enabled(self, context):
    if not self.enabled and not self.baked:
        restore(self)
    _upd(self, context)


def _upd_input_name(self, context):
    old = self.get("_prev", "")
    scene = self.id_data
    if old and old != self.name:
        for m in scene.pulse_mappings:
            if m.input_name == old:
                m.input_name = self.name
    self["_prev"] = self.name


def _upd_band(self, context):
    if self.analyzed and self.filepath:
        try:
            analyze_input(context.scene, self)
        except Exception:
            self.analyzed = False
    _upd(self, context)


def analyze_input(scene, inp):
    samples, rate = load_samples(inp.filepath)
    fps = scene_fps(scene)
    amp, flux = compute_signals(samples, rate, fps, inp.band)
    store_signal(scene, inp, amp, flux, fps)
    inp.analyzed = True
    return len(amp)


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------

class PULSE_PG_input(PropertyGroup):
    name: StringProperty(name="Nom", default="Entree", update=_upd_input_name)
    uid: StringProperty()
    kind: EnumProperty(
        name="Type",
        items=[("BPM", "BPM", "Grille rythmique reguliere", "TIME", 0),
               ("AUDIO", "Audio", "Analyse d'un fichier son", "SOUND", 1)],
        update=_upd,
    )
    bpm: FloatProperty(name="BPM", default=120.0, min=1.0, max=999.0, update=_upd)
    subdivision: EnumProperty(
        name="Division",
        items=[("0.25", "Ronde", "Une fois par mesure (4/4)"),
               ("0.5", "Blanche", "Tous les 2 temps"),
               ("1", "Noire", "Chaque temps"),
               ("2", "Croche", "2 fois par temps"),
               ("4", "Double croche", "4 fois par temps")],
        default="1",
        update=_upd,
    )
    start_frame: FloatProperty(name="Debut", default=1.0,
                               description="Frame ou commence la musique", update=_upd)
    offset: FloatProperty(name="Decalage", default=0.0,
                          description="Decale tous les impacts (en frames)", update=_upd)
    filepath: StringProperty(name="Fichier", subtype="FILE_PATH")
    band: EnumProperty(
        name="Bande",
        items=[("FULL", "Tout", "Tout le spectre"),
               ("LOW", "Basses", "20-150 Hz : kick, basse"),
               ("MID", "Mediums", "150-2000 Hz : snare, voix"),
               ("HIGH", "Aigus", "2-20 kHz : hi-hats, cymbales")],
        default="FULL",
        update=_upd_band,
    )
    detect: EnumProperty(
        name="Detection",
        items=[("ONSET", "Attaques", "Detecte les attaques (recommande)"),
               ("LEVEL", "Niveau", "Declenche quand le volume passe le seuil")],
        default="ONSET",
        update=_upd,
    )
    threshold: FloatProperty(name="Seuil", default=0.3, min=0.0, max=1.0,
                             subtype="FACTOR", update=_upd)
    min_gap: FloatProperty(name="Ecart mini", default=4.0, min=0.0, max=500.0,
                           description="Nombre de frames minimum entre deux impacts",
                           update=_upd)
    smoothing: FloatProperty(name="Lissage", default=0.0, min=0.0, max=0.98,
                             subtype="FACTOR",
                             description="Relachement du mode Suivre", update=_upd)
    analyzed: BoolProperty(default=False)


class PULSE_PG_mapping(PropertyGroup):
    target: PointerProperty(type=bpy.types.ID)
    data_path: StringProperty()
    array_index: IntProperty(name="Composante", default=-1, min=-1, max=31,
                             description="-1 = toutes les composantes (X, Y, Z...)",
                             update=_upd)
    label: StringProperty()
    input_name: StringProperty(name="Entree", update=_upd)
    mode: EnumProperty(
        name="Mode",
        items=[("PULSE", "Pulse", "Saute a Max a chaque impact puis redescend"),
               ("FOLLOW", "Suivre", "Suit le volume de l'audio en continu"),
               ("STEP", "Escalier", "Ajoute (Max - Min) a chaque impact")],
        default="PULSE",
        update=_upd,
    )
    value_min: FloatProperty(name="Min", default=0.0, update=_upd)
    value_max: FloatProperty(name="Max", default=1.0, update=_upd)
    attack: FloatProperty(name="Attaque", default=0.0, min=0.0, max=200.0,
                          description="Frames de montee avant l'impact", update=_upd)
    decay: FloatProperty(name="Retombee", default=6.0, min=0.0, max=500.0,
                         description="Frames de retour a Min apres l'impact", update=_upd)
    curve: FloatProperty(name="Courbe", default=2.0, min=0.2, max=8.0,
                         description="1 = lineaire, plus haut = retombee plus seche",
                         update=_upd)
    invert: BoolProperty(name="Inverser", default=False, update=_upd)
    enabled: BoolProperty(name="Actif", default=True, update=_upd_enabled)
    baked: BoolProperty(default=False)


# ---------------------------------------------------------------------------
# Operateurs
# ---------------------------------------------------------------------------

def _unique_name(scene, base):
    names = {i.name for i in scene.pulse_inputs}
    k = 1
    while f"{base} {k}" in names:
        k += 1
    return f"{base} {k}"


def _new_input(scene, kind):
    inp = scene.pulse_inputs.add()
    inp.uid = uuid.uuid4().hex[:12]
    inp.kind = kind
    inp.name = _unique_name(scene, "BPM" if kind == "BPM" else "Audio")
    inp["_prev"] = inp.name
    inp.start_frame = scene.frame_start
    scene.pulse_input_index = len(scene.pulse_inputs) - 1
    return inp


def _active_input(context):
    sc = context.scene
    i = sc.pulse_input_index
    if 0 <= i < len(sc.pulse_inputs):
        return sc.pulse_inputs[i]
    return None


def _active_mapping(context):
    sc = context.scene
    i = sc.pulse_mapping_index
    if 0 <= i < len(sc.pulse_mappings):
        return sc.pulse_mappings[i]
    return None


def _sound_strips(scene):
    se = scene.sequence_editor
    if not se:
        return []
    coll = getattr(se, "strips_all", None) or getattr(se, "sequences_all", None) or []
    return [s for s in coll if s.type == "SOUND"]


class PULSE_OT_input_add(Operator):
    bl_idname = "pulse.input_add"
    bl_label = "Ajouter une entree"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(items=[("BPM", "BPM", ""), ("AUDIO", "Audio", "")])

    def execute(self, context):
        inp = _new_input(context.scene, self.kind)
        if self.kind == "AUDIO":
            strips = _sound_strips(context.scene)
            if strips:
                inp.filepath = strips[0].sound.filepath
                inp.start_frame = strips[0].frame_start
        return {"FINISHED"}


class PULSE_OT_input_remove(Operator):
    bl_idname = "pulse.input_remove"
    bl_label = "Supprimer l'entree"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_input(context) is not None

    def execute(self, context):
        sc = context.scene
        inp = _active_input(context)
        store = sc.get("pulse_cache")
        if store is not None and inp.uid in store:
            del store[inp.uid]
        _SIGNAL.pop(inp.uid, None)
        _clear_memos()
        sc.pulse_inputs.remove(sc.pulse_input_index)
        sc.pulse_input_index = max(0, sc.pulse_input_index - 1)
        apply_scene(sc)
        return {"FINISHED"}


class PULSE_OT_analyze(Operator):
    bl_idname = "pulse.analyze"
    bl_label = "Analyser"
    bl_description = "Decode le fichier audio et detecte les impacts"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        inp = _active_input(context)
        return inp is not None and inp.kind == "AUDIO" and bool(inp.filepath)

    def execute(self, context):
        inp = _active_input(context)
        win = context.window
        if win:
            win.cursor_set("WAIT")
        try:
            n = analyze_input(context.scene, inp)
        except Exception as e:
            self.report({"ERROR"}, f"Analyse impossible : {e}")
            return {"CANCELLED"}
        finally:
            if win:
                win.cursor_set("DEFAULT")
        hits = get_hits(context.scene, inp)
        self.report({"INFO"}, f"{n} frames analysees, {len(hits)} impacts")
        apply_scene(context.scene)
        _redraw_all()
        return {"FINISHED"}


class PULSE_OT_use_vse_sound(Operator):
    bl_idname = "pulse.use_vse_sound"
    bl_label = "Prendre le son du montage"
    bl_description = "Utilise le premier clip son du sequenceur (fichier + position)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        inp = _active_input(context)
        strips = _sound_strips(context.scene)
        if inp is None or not strips:
            self.report({"WARNING"}, "Aucun clip son dans le sequenceur")
            return {"CANCELLED"}
        inp.filepath = strips[0].sound.filepath
        inp.start_frame = strips[0].frame_start
        return bpy.ops.pulse.analyze()


class PULSE_OT_add_to_vse(Operator):
    bl_idname = "pulse.add_to_vse"
    bl_label = "Ajouter au montage"
    bl_description = "Place le fichier dans le sequenceur pour l'entendre en lecture"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        inp = _active_input(context)
        return inp is not None and bool(inp.filepath)

    def execute(self, context):
        sc = context.scene
        inp = _active_input(context)
        se = sc.sequence_editor_create()
        coll = getattr(se, "strips", None) or se.sequences
        used = {s.channel for s in _sound_strips(sc)}
        ch = 1
        while ch in used:
            ch += 1
        coll.new_sound(name=inp.name, filepath=bpy.path.abspath(inp.filepath),
                       channel=ch, frame_start=int(round(inp.start_frame)))
        sc.sync_mode = "AUDIO_SYNC"
        return {"FINISHED"}


class PULSE_OT_detect_bpm(Operator):
    bl_idname = "pulse.detect_bpm"
    bl_label = "Detecter le BPM"
    bl_description = "Estime le tempo du fichier et cree une entree BPM calee dessus"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        inp = _active_input(context)
        return inp is not None and inp.kind == "AUDIO" and bool(inp.filepath)

    def execute(self, context):
        sc = context.scene
        src = _active_input(context)
        try:
            samples, rate = load_samples(src.filepath)
            bpm, off = detect_bpm(samples, rate)
        except Exception as e:
            self.report({"ERROR"}, f"Detection impossible : {e}")
            return {"CANCELLED"}
        start, src_name = src.start_frame, src.name
        inp = _new_input(sc, "BPM")
        inp.name = _unique_name(sc, f"{round(bpm)} BPM")
        inp["_prev"] = inp.name
        inp.bpm = round(bpm, 2)
        inp.start_frame = start
        inp.offset = round(off * scene_fps(sc), 2)
        self.report({"INFO"}, f"{src_name} : ~{bpm:.1f} BPM (a verifier, peut etre x2 ou /2)")
        return {"FINISHED"}


class PULSE_OT_use_property(Operator):
    bl_idname = "pulse.use_property"
    bl_label = "Utiliser dans Pulse Sync"
    bl_description = "Fait reagir cette propriete au rythme"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        idb, path, index = None, None, -1
        prop = getattr(context, "property", None)
        if prop and prop[0] is not None:
            idb, path, index = prop
        else:
            ptr = getattr(context, "button_pointer", None)
            bprop = getattr(context, "button_prop", None)
            if ptr is not None and bprop is not None:
                idb = ptr.id_data
                path = ptr.path_from_id(bprop.identifier)
        if idb is None or not path:
            self.report({"WARNING"}, "Propriete non reconnue")
            return {"CANCELLED"}

        if getattr(idb, "is_embedded_data", False):
            owner, prefix = embedded_owner(idb)
            if owner is not None:
                idb, path = owner, f"{prefix}.{path}"

        sc = context.scene
        m = sc.pulse_mappings.add()
        m.target = idb
        m.data_path = path
        m.array_index = index if index is not None else -1
        try:
            owner, attr = resolve(m)
            cur = read_raw(owner, attr)
            sample = cur[max(0, m.array_index)] if is_array(cur) else cur
            if not isinstance(sample, (int, float, bool)):
                raise TypeError
        except Exception:
            sc.pulse_mappings.remove(len(sc.pulse_mappings) - 1)
            self.report({"WARNING"}, "Seules les valeurs numeriques sont supportees")
            return {"CANCELLED"}

        m["orig"] = snapshot(m)
        base = float(sample)
        if isinstance(sample, bool):
            m.value_min, m.value_max = 0.0, 1.0
        else:
            m.value_min, m.value_max = base, base + 1.0
        suffix = f"[{m.array_index}]" if m.array_index >= 0 and is_array(cur) else ""
        m.label = f"{idb.name} > {attr.strip('[]').strip(chr(34))}{suffix}"

        inp = _active_input(context)
        if inp is None:
            inp = _new_input(sc, "BPM")
        m.input_name = inp.name
        sc.pulse_mapping_index = len(sc.pulse_mappings) - 1
        apply_scene(sc)
        self.report({"INFO"}, f"Lie a '{inp.name}' : {m.label}")
        return {"FINISHED"}


class PULSE_OT_mapping_remove(Operator):
    bl_idname = "pulse.mapping_remove"
    bl_label = "Supprimer la liaison"
    bl_description = "Supprime la liaison et remet la valeur d'origine"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_mapping(context) is not None

    def execute(self, context):
        sc = context.scene
        m = _active_mapping(context)
        if not m.baked:
            restore(m)
        sc.pulse_mappings.remove(sc.pulse_mapping_index)
        sc.pulse_mapping_index = max(0, sc.pulse_mapping_index - 1)
        return {"FINISHED"}


def bake_mapping(scene, m):
    owner, attr = resolve(m)
    fs, fe = scene.frame_start, scene.frame_end
    frames = list(range(fs, fe + 1))
    vals = [mapping_value(scene, m, f) for f in frames]
    if not vals or vals[0] is None:
        return 0
    keep = []
    for i, f in enumerate(frames):
        v = vals[i]
        prev_ = vals[i - 1] if i > 0 else None
        next_ = vals[i + 1] if i < len(vals) - 1 else None
        if prev_ is None or next_ is None or abs(v - prev_) > 1e-6 or abs(v - next_) > 1e-6:
            keep.append((f, v))

    for f, v in keep:
        write_value(m, v)
        owner.keyframe_insert(attr, index=m.array_index, frame=f, group="Pulse Sync")

    # interpolation lineaire sur les cles creees
    fcs = fcurves_of(owner.id_data)
    if fcs is not None:
        full = owner.path_from_id() + attr if attr.startswith("[") else owner.path_from_id(attr)
        kept = {float(f) for f, _ in keep}
        for fc in fcs:
            if fc.data_path == full and (m.array_index < 0 or fc.array_index == m.array_index):
                for kp in fc.keyframe_points:
                    if kp.co.x in kept:
                        kp.interpolation = "LINEAR"
    m["baked_frames"] = [f for f, _ in keep]
    m.baked = True
    return len(keep)


def clear_bake(m):
    try:
        owner, attr = resolve(m)
    except Exception:
        m.baked = False
        return
    for f in list(m.get("baked_frames", [])):
        try:
            owner.keyframe_delete(attr, index=m.array_index, frame=f)
        except Exception:
            pass
    fcs = fcurves_of(owner.id_data)
    if fcs is not None:
        for fc in list(fcs):
            if len(fc.keyframe_points) == 0:
                fcs.remove(fc)
    if "baked_frames" in m:
        del m["baked_frames"]
    m.baked = False


class PULSE_OT_bake(Operator):
    bl_idname = "pulse.bake"
    bl_label = "Baker"
    bl_description = "Ecrit de vraies keyframes sur la plage de la scene"
    bl_options = {"REGISTER", "UNDO"}
    all: BoolProperty(default=False)

    def execute(self, context):
        sc = context.scene
        targets = list(sc.pulse_mappings) if self.all else [_active_mapping(context)]
        total = 0
        for m in targets:
            if m is None or m.baked or not m.enabled:
                continue
            try:
                total += bake_mapping(sc, m)
            except Exception as e:
                self.report({"WARNING"}, f"{m.label} : {e}")
        sc.frame_set(sc.frame_current)
        self.report({"INFO"}, f"{total} keyframes creees")
        return {"FINISHED"}


class PULSE_OT_clear_bake(Operator):
    bl_idname = "pulse.clear_bake"
    bl_label = "Effacer le bake"
    bl_description = "Supprime uniquement les keyframes creees par Pulse Sync"
    bl_options = {"REGISTER", "UNDO"}
    all: BoolProperty(default=False)

    def execute(self, context):
        sc = context.scene
        targets = list(sc.pulse_mappings) if self.all else [_active_mapping(context)]
        for m in targets:
            if m is not None and m.baked:
                clear_bake(m)
        apply_scene(sc)
        return {"FINISHED"}


class PULSE_OT_markers(Operator):
    bl_idname = "pulse.markers"
    bl_label = "Marqueurs sur les impacts"
    bl_description = "Place un marqueur de timeline sur chaque impact de l'entree active"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_input(context) is not None

    def execute(self, context):
        sc = context.scene
        for mk in [mk for mk in sc.timeline_markers if mk.name.startswith("PS_")]:
            sc.timeline_markers.remove(mk)
        hits = get_hits(sc, _active_input(context))
        n = 0
        for h in hits:
            f = int(round(h))
            if sc.frame_start <= f <= sc.frame_end:
                n += 1
                sc.timeline_markers.new(f"PS_{n}", frame=f)
        self.report({"INFO"}, f"{n} marqueurs")
        return {"FINISHED"}


class PULSE_OT_markers_clear(Operator):
    bl_idname = "pulse.markers_clear"
    bl_label = "Effacer les marqueurs"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sc = context.scene
        for mk in [mk for mk in sc.timeline_markers if mk.name.startswith("PS_")]:
            sc.timeline_markers.remove(mk)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

class PULSE_UL_inputs(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False,
                 icon="SOUND" if item.kind == "AUDIO" else "TIME")
        if item.kind == "BPM":
            row.label(text=f"{item.bpm:g} BPM")
        elif get_signal(context.scene, item) is None:
            row.label(text="a analyser", icon="ERROR")
        else:
            row.label(text=f"{len(get_hits(context.scene, item))} impacts")


class PULSE_UL_mappings(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        row.label(text=item.label or item.data_path,
                  icon="KEYFRAME_HLT" if item.baked else "DECORATE_DRIVER")
        row.label(text=item.input_name)


class PULSE_PT_base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Pulse Sync"


class PULSE_PT_inputs(PULSE_PT_base, Panel):
    bl_label = "Entrees"

    def draw(self, context):
        sc = context.scene
        layout = self.layout
        row = layout.row()
        row.template_list("PULSE_UL_inputs", "", sc, "pulse_inputs", sc, "pulse_input_index", rows=3)
        col = row.column(align=True)
        col.operator("pulse.input_add", text="", icon="TIME").kind = "BPM"
        col.operator("pulse.input_add", text="", icon="SOUND").kind = "AUDIO"
        col.separator()
        col.operator("pulse.input_remove", text="", icon="REMOVE")

        inp = _active_input(context)
        if inp is None:
            layout.label(text="Ajoute une entree BPM ou Audio", icon="INFO")
            return

        box = layout.box()
        col = box.column(align=True)
        if inp.kind == "BPM":
            col.prop(inp, "bpm")
            col.prop(inp, "subdivision")
            col.prop(inp, "start_frame")
            col.prop(inp, "offset")
        else:
            col.prop(inp, "filepath", text="")
            row = col.row(align=True)
            row.operator("pulse.analyze", icon="FILE_REFRESH")
            row.operator("pulse.use_vse_sound", text="", icon="SEQUENCE")
            row.operator("pulse.add_to_vse", text="", icon="ADD")
            if inp.analyzed and get_signal(sc, inp) is None:
                col.label(text="Cadence changee : relance l'analyse", icon="ERROR")
            col.separator()
            col.prop(inp, "band")
            col.prop(inp, "detect")
            col.prop(inp, "threshold")
            col.prop(inp, "min_gap")
            col.prop(inp, "smoothing")
            col.separator()
            col.prop(inp, "start_frame")
            col.prop(inp, "offset")
            col.separator()
            col.operator("pulse.detect_bpm", icon="TIME")


class PULSE_PT_mappings(PULSE_PT_base, Panel):
    bl_label = "Liaisons"

    def draw(self, context):
        sc = context.scene
        layout = self.layout
        row = layout.row()
        row.template_list("PULSE_UL_mappings", "", sc, "pulse_mappings", sc, "pulse_mapping_index", rows=3)
        col = row.column(align=True)
        col.operator("pulse.mapping_remove", text="", icon="REMOVE")

        m = _active_mapping(context)
        if m is None:
            layout.label(text="Clic droit sur une propriete >", icon="INFO")
            layout.label(text="'Utiliser dans Pulse Sync'")
            return

        box = layout.box()
        col = box.column(align=True)
        col.label(text=m.label, icon="RNA")
        col.prop_search(m, "input_name", sc, "pulse_inputs", text="Entree")
        col.prop(m, "mode")
        col.separator()
        row = col.row(align=True)
        row.prop(m, "value_min")
        row.prop(m, "value_max", text="Pas" if m.mode == "STEP" else "Max")
        if m.mode != "FOLLOW":
            col.prop(m, "attack")
        if m.mode == "PULSE":
            col.prop(m, "decay")
            col.prop(m, "curve")
        if m.mode != "STEP":
            col.prop(m, "invert")
        col.prop(m, "array_index")

        row = box.row(align=True)
        if m.baked:
            row.label(text="Bake (live desactive)", icon="KEYFRAME_HLT")
            row.operator("pulse.clear_bake", text="", icon="X").all = False
        else:
            row.operator("pulse.bake", icon="KEYFRAME").all = False


class PULSE_PT_tools(PULSE_PT_base, Panel):
    bl_label = "Outils"

    def draw(self, context):
        sc = context.scene
        col = self.layout.column(align=True)
        row = col.row(align=True)
        row.operator("pulse.bake", text="Tout baker", icon="KEYFRAME").all = True
        row.operator("pulse.clear_bake", text="", icon="X").all = True
        col.separator()
        row = col.row(align=True)
        row.operator("pulse.markers", icon="MARKER_HLT")
        row.operator("pulse.markers_clear", text="", icon="X")
        col.separator()
        col.prop(sc, "pulse_show_overlay")


def draw_context_menu(self, context):
    self.layout.separator()
    self.layout.operator(PULSE_OT_use_property.bl_idname, icon="SOUND")


# ---------------------------------------------------------------------------
# Forme d'onde dans la timeline
# ---------------------------------------------------------------------------

def draw_overlay():
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader
    except Exception:
        return
    ctx = bpy.context
    sc = ctx.scene
    if sc is None or not getattr(sc, "pulse_show_overlay", False):
        return
    i = sc.pulse_input_index
    if not (0 <= i < len(sc.pulse_inputs)):
        return
    inp = sc.pulse_inputs[i]
    region = ctx.region
    v2d = region.view2d
    f0 = v2d.region_to_view(0, 0)[0]
    f1 = v2d.region_to_view(region.width, 0)[0]
    # taille adaptee aux ecrans Retina et a la hauteur de la timeline
    px = ctx.preferences.system.pixel_size * ctx.preferences.view.ui_scale
    base = 22.0 * px                                   # au-dessus de la barre de defilement
    h = max(30.0 * px, (region.height - base) * 0.55)  # ~la moitie de la timeline

    def x_of(frame):
        return v2d.view_to_region(frame, 0, clip=False)[0]

    wave, thr_line = [], []
    if inp.kind == "AUDIO":
        proc = get_proc(sc, inp)
        if proc is not None:
            sig = proc["flux"] if inp.detect == "ONSET" else proc["amp"]
            start = inp.start_frame + inp.offset
            a = max(0, int(f0 - start))
            b = min(len(sig), int(f1 - start) + 2)
            step = max(1, (b - a) // max(1, region.width))
            for k in range(a, b, step):
                x = x_of(start + k)
                wave += [(x, base), (x, base + float(sig[k]) * h)]
            y = base + inp.threshold * h
            thr_line = [(0, y), (region.width, y)]

    hits = get_hits(sc, inp)
    lines = []
    if len(hits):
        a = int(np.searchsorted(hits, f0))
        b = int(np.searchsorted(hits, f1))
        if b - a < 2000:
            for hf in hits[a:b]:
                x = x_of(hf)
                lines += [(x, base), (x, base + h)]

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    # fond sombre pour que la forme d'onde ressorte
    w = float(region.width)
    bg = batch_for_shader(shader, "TRIS", {"pos": [(0, base), (w, base), (w, base + h),
                                                   (0, base), (w, base + h), (0, base + h)]})
    shader.bind()
    shader.uniform_float("color", (0.0, 0.0, 0.0, 0.35))
    bg.draw(shader)
    try:
        gpu.state.line_width_set(max(1.0, 1.5 * px))
    except Exception:
        pass
    for pts, col in ((wave, (0.35, 0.75, 1.0, 0.55)),
                     (lines, (1.0, 0.35, 0.3, 0.85)),
                     (thr_line, (1.0, 0.85, 0.2, 0.9))):
        if pts:
            batch = batch_for_shader(shader, "LINES", {"pos": pts})
            shader.bind()
            shader.uniform_float("color", col)
            batch.draw(shader)
    try:
        gpu.state.line_width_set(1.0)
    except Exception:
        pass
    gpu.state.blend_set("NONE")


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

@persistent
def on_frame_change(scene, *args):
    apply_scene(scene)


@persistent
def on_load(*args):
    _SIGNAL.clear()
    _clear_memos()


# ---------------------------------------------------------------------------
# Enregistrement
# ---------------------------------------------------------------------------

classes = (
    PULSE_PG_input,
    PULSE_PG_mapping,
    PULSE_OT_input_add,
    PULSE_OT_input_remove,
    PULSE_OT_analyze,
    PULSE_OT_use_vse_sound,
    PULSE_OT_add_to_vse,
    PULSE_OT_detect_bpm,
    PULSE_OT_use_property,
    PULSE_OT_mapping_remove,
    PULSE_OT_bake,
    PULSE_OT_clear_bake,
    PULSE_OT_markers,
    PULSE_OT_markers_clear,
    PULSE_UL_inputs,
    PULSE_UL_mappings,
    PULSE_PT_inputs,
    PULSE_PT_mappings,
    PULSE_PT_tools,
)


def register():
    global _DRAW_HANDLE
    for c in classes:
        bpy.utils.register_class(c)
    S = bpy.types.Scene
    S.pulse_inputs = CollectionProperty(type=PULSE_PG_input)
    S.pulse_input_index = IntProperty(update=lambda s, c: _redraw_all())
    S.pulse_mappings = CollectionProperty(type=PULSE_PG_mapping)
    S.pulse_mapping_index = IntProperty()
    S.pulse_show_overlay = BoolProperty(
        name="Forme d'onde dans la timeline", default=True,
        update=lambda s, c: _redraw_all())

    if on_frame_change not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(on_frame_change)
    if on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_load)
    bpy.types.UI_MT_button_context_menu.append(draw_context_menu)
    _DRAW_HANDLE = bpy.types.SpaceDopeSheetEditor.draw_handler_add(
        draw_overlay, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceDopeSheetEditor.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None
    bpy.types.UI_MT_button_context_menu.remove(draw_context_menu)
    if on_frame_change in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(on_frame_change)
    if on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load)
    S = bpy.types.Scene
    for p in ("pulse_inputs", "pulse_input_index", "pulse_mappings",
              "pulse_mapping_index", "pulse_show_overlay"):
        if hasattr(S, p):
            delattr(S, p)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    _SIGNAL.clear()
    _clear_memos()


if __name__ == "__main__":
    register()
