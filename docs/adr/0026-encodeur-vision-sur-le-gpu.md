# 0026. Calculer l'encodeur vision sur le GPU sans y garder ses poids

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #165

## Contexte

Sur un Ryzen 9 3900X, la tour vision met environ deux minutes et demie pour une image de 1024 × 768 (4144 patchs), sur les quelque
quatre minutes qui précèdent la réponse. Ses poids BF16 pèsent 3,1 Gio, alors que le cache d'experts occupe déjà toute la VRAM
laissée libre, et elle ne sert que pour les prompts qui montrent une image.

## Décision

Avec un GPU, seuls les produits matriciels et l'attention de la tour y sont calculés (`Device::matmul`, `Device::attend`). Les
poids restent en RAM et passent, matrice par matrice, par un tampon fixe de la carte ; le travail est découpé pour tenir dans ce
tampon, rendu après chaque image. Les normes, rotations, activations et la fusion des patchs restent sur le CPU, avec le code de
la référence. Si le GPU échoue, l'image est recalculée par le CPU.

Un modèle qui voit laisse 512 Mio de VRAM libres en plus au chargement : mémoire pleine, le pilote plaçait les tampons de
l'encodeur là où la carte les lit lentement, et l'encodage prenait 44 s au lieu de 12.

La sortie du GPU est comparée à celle du CPU à un centième de la plus grande valeur près (les sommes changent d'ordre, puis les
deux arrondissent en BF16) ; les produits et l'attention seuls, à 1e-4 près. Les écarts mesurés sont de l'ordre de 2e-6.

## Alternatives écartées

- **Garder la tour en VRAM** : 3,1 Gio pris au cache d'experts à chaque token, pour un calcul occasionnel.
- **Garder les activations sur le GPU**, avec des shaders pour les normes, les rotations et les activations : il resterait au
  mieux quelques secondes à gagner sur les 12, devant environ 60 s de lecture du tronc, pour beaucoup plus de code à comparer à la
  référence.
- **Les attentions avec des sommes privées par invocation** : des tableaux de 1 Kio débordent des registres, et l'attention
  prenait 30 s au lieu de 3.

## Conséquences

Pour une image de 1024 × 768, sur une Radeon AI PRO R9700, l'encodeur prend environ 12 s et la réponse commence après environ
76 s, contre 259 s. Un modèle qui voit a environ 2 % d'emplacements d'experts en moins. Le planificateur montre les 512 Mio
gardés libres. Sans GPU, rien ne change.
