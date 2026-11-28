# Pulse Sync

**Anime n'importe quelle propriété Blender sur le rythme d'une musique.**
*Drive any Blender property from the beat of your music.* — [English below](#english)

<!-- Remplace cette ligne par un GIF ou une capture : ![Pulse Sync](docs/demo.gif) -->

Blender 4.2+ · Extension · Aucune dépendance externe · Licence GPL-3.0

---

## Français

### Ce que ça fait

Tu as une musique et une scène, et tu veux que la scène bouge avec le son. À la main, il faudrait placer une keyframe sur chaque temps. Pulse Sync le fait à partir du son lui-même :

1. Tu ajoutes une **entrée** : un tempo (BPM) ou un fichier audio.
2. Tu fais un **clic droit sur n'importe quelle propriété** puis **Utiliser dans Pulse Sync**.
3. La propriété réagit **en direct** dans le viewport.
4. Quand le résultat te plaît, tu **bakes** en vraies keyframes.

### Fonctionnalités

- **Deux types d'entrées**
  - **BPM** : grille rythmique (ronde, blanche, noire, croche, double croche) avec décalage.
  - **Audio** : analyse d'un fichier (mp3, wav, flac…) par bande de fréquences (tout, basses, médiums, aigus), avec détection des attaques ou du niveau, seuil, écart minimum et lissage.
- **Fonctionne sur presque tout** : transformations, puissance et couleur des lumières, sockets de shaders, entrées de Geometry Nodes, propriétés personnalisées, caméras…
- **Trois modes**
  - **Pulse** : saute à Max à chaque impact puis redescend (attaque, retombée, courbe réglables).
  - **Suivre** : suit le volume de l'audio en continu.
  - **Escalier** : ajoute un pas à chaque impact (idéal pour des rotations cumulées).
- **Forme d'onde dans la timeline**, avec la ligne du seuil et les impacts.
- **Détection automatique du BPM** à partir d'un fichier audio.
- **Marqueurs** de timeline sur chaque impact.
- **Bake** en keyframes, avec suppression propre : seules les clés créées par l'addon sont effacées.
- Ajout du son au **séquenceur** en un clic, pour l'entendre pendant la lecture.

### Installation

1. Télécharge le fichier `pulse_sync_vX.X.zip` dans la page **[Releases](../../releases)**. Ne le décompresse pas.
2. Dans Blender : **Édition > Préférences > Get Extensions**.
3. Clique sur **▾** (en haut à droite) **> Install from Disk…** et choisis le zip.
4. L'onglet **Pulse Sync** apparaît dans la sidebar de la vue 3D (touche **N**).

### Démarrage rapide

1. Dans **Entrées**, clique sur **♫**, choisis ton fichier audio, puis **Analyser**.
2. Règle la **Bande** (ex. *Basses* pour le kick) et le **Seuil** en regardant les impacts rouges dans la timeline.
3. Sélectionne une lumière, fais un clic droit sur **Puissance** puis **Utiliser dans Pulse Sync**.
4. Dans **Liaisons**, règle **Min**, **Max** et le **Mode**.
5. Lance la lecture (**Espace**), puis **Tout baker** avant le rendu final.

### Conseils

- Pour l'effet « alarme » : bande *Basses*, mode *Pulse*, retombée de 3 à 5 frames.
- Pour des néons qui respirent : mode *Suivre*, lissage de l'entrée vers 0,8, Min au-dessus de 0.
- Le BPM détecté peut être doublé ou divisé par deux : vérifie-le à l'oreille.
- Si tu changes la cadence (fps) de la scène, relance l'analyse audio.
- Bake toujours avant un rendu final : c'est plus fiable que le mode live.

### Compatibilité

Blender **4.2 et plus**, testé principalement sur 4.2. Fonctionne avec Cycles et EEVEE.

### Licence

[GPL-3.0-or-later](LICENSE), comme Blender.

---

## English

### What it does

Pulse Sync makes any property move with your music. Add an input (a BPM grid or an audio file), right-click any property and choose **Utiliser dans Pulse Sync** ("Use in Pulse Sync"). The property reacts live in the viewport, then you bake it to regular keyframes.

### Features

- **BPM input**: rhythmic grid with subdivision and offset.
- **Audio input**: per-band analysis (full, lows, mids, highs), onset or level detection, threshold, minimum gap, smoothing.
- **Works on almost anything**: transforms, light power and color, shader sockets, Geometry Nodes inputs, custom properties, cameras.
- **Three modes**: **Pulse** (hit and decay), **Suivre** / Follow (tracks the loudness), **Escalier** / Step (adds a step on every hit).
- **Waveform overlay** in the timeline, with threshold line and hits.
- **Automatic BPM detection**, timeline markers on hits, one-click sound strip in the sequencer.
- **Bake to keyframes**, and clean removal of only the keys the add-on created.

### Install

Download `pulse_sync_vX.X.zip` from **[Releases](../../releases)**, then in Blender: **Edit > Preferences > Get Extensions > ▾ > Install from Disk…**. The **Pulse Sync** tab shows up in the 3D Viewport sidebar (**N**).

The interface is in French for now; contributions for an English translation are welcome.

### License

[GPL-3.0-or-later](LICENSE).
