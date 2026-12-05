# Vidéos et photos du site (`site/media/`)

Deux prises du pendule réel sont versionnées et insérées en dur dans `site/index.modele.html` (section « Banc réel ») :

| Fichier | Contenu | Image d'attente |
|---|---|---|
| `pendule-essai.mp4` (4,3 Mo) | le bras du pendule s'incline puis revient vers la verticale lors d'un essai au banc | `pendule-essai.jpg` |
| `pendule-tete.mp4` (3,5 Mo) | la tête orientable en gros plan : l'hélice et sa cage basculent par rapport au bras | `pendule-tete.jpg` |

Format conseillé pour une nouvelle vidéo (léger, lisible partout, sans son) :

```bash
ffmpeg -i source.mov -vf "scale=1280:-2,fps=30" -c:v libx264 -crf 28 -preset slow -an -movflags +faststart nouvelle.mp4
ffmpeg -ss 3 -i nouvelle.mp4 -frames:v 1 -vf scale=1280:-2 -q:v 4 nouvelle.jpg
```
