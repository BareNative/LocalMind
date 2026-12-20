# 0018. Enchaîner sur le GPU les étapes d'une sous-couche dans des programmes

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #8, #53, #54, #55, #56

## Contexte

Avec le tronc en VRAM, chaque sous-couche soumettait ses produits, attendait, puis appliquait sur le CPU les normes, les
activations et les mises à jour d'état. Ces allers-retours (plus de 200 soumissions par token) et les étapes d'un seul fil sur
l'hôte bornaient la vitesse.

## Décision

Le périphérique de calcul exécute des **programmes** (`compute::Program`) : une liste de transferts, de produits et d'étapes,
enregistrée dans une seule soumission.

- Les valeurs intermédiaires et les états récurrents vivent dans une **mémoire de travail** du périphérique, adressée en
  floats. Des **réserves** (`addStore`) en gardent des copies pour les points de reprise.
- Un programme ne dit pas ses barrières : le périphérique les déduit des plages que chaque étape lit et écrit. Les étapes qui
  ne partagent rien peuvent s'exécuter en même temps.
- Les shaders des étapes partagent la disposition des produits (les poids ou constantes, puis la mémoire de travail), si bien
  que les produits et l'arrondi FP8 existants servent tels quels.
- Chaque étape a son noyau CPU dans `lm.kernels`, que le moteur CPU utilise : c'est la référence (ADR 0004). L'arithmétique
  des shaders n'est pas identique au bit près (`exp`, ordre des sommes, somme des carrés en float) ; les arrondis BF16 et FP8
  le sont.

## Alternatives écartées

- **Un shader par sous-couche entière** : aucune étape ne se comparerait seule à la référence, et chaque variante de couche en
  demanderait un.
- **Des méthodes du périphérique par sous-couche** (`runMixer`, `runFeedForward`) : le moteur ne pourrait pas enchaîner deux
  sous-couches dans une soumission, ce que demande #56.
- **Des barrières écrites par le moteur** : une barrière oubliée ne se voit que sur certains pilotes.

- L'état des couches GDP (mémoire et convolution) reste sur le périphérique tant que leurs matrices y sont. Les points de
  reprise et les préfixes gardés le copient vers l'hôte, dans la même forme que celui des couches restées sur le CPU ; le
  journal des tokens à reprendre (ADR 0009) le copie dans des réserves, sans quitter le périphérique.
- Quand toutes les sous-couches de tous les blocs sont sur le périphérique, **un programme calcule un token entier** (#56) :
  les flux résiduels restent dans la mémoire de travail, le routeur choisit les experts sur le périphérique et leurs produits
  sont lancés par des dispatchs indirects dans les seules arènes qui les portent. Si un expert choisi n'est pas en VRAM, un
  drapeau (le float 0 de la mémoire de travail) arrête le programme : les étapes suivantes ne calculent rien, l'hôte calcule
  les experts de ce bloc comme avant, puis un nouveau programme reprend à sa sous-couche feed-forward.
- Les petits lots dont on veut les logits (la vérification de la prédiction multi-tokens) passent eux aussi par ce
  programme, un token après l'autre : `forward` et `forwardMany` font ainsi la même arithmétique, au bit près. Un prompt
  reste lu couche par couche, ses experts lus une fois.
- Le temps par partie du modèle vient des horodatages Vulkan du programme, plus de chronomètres de l'hôte autour de chaque
  sous-couche.
- `LoadOptions::devicePrograms = false` garde les étapes sur l'hôte, comme référence des scénarios.

## Conséquences

Une étape nouvelle demande un noyau CPU, un shader et les plages qu'il lit et écrit ; une plage fausse donne un résultat faux
sans erreur sur certains pilotes, d'où la comparaison avec le CPU, aussi sur lavapipe en CI. La mémoire de travail et les
réserves sont prises sur la VRAM, donc sur le cache d'experts.

Mélangeurs GDP (#53), Mistral 5 Nano sur une Radeon AI PRO R9700 (RADV), 154 tokens, tronc en VRAM : l'attention linéaire
passe de 30,3 à 28,4 ms par token et la génération de 13,1 à 13,6 tokens/s, avec les mêmes douze premiers tokens. Le gain reste
petit, et le chronomètre du mélangeur compte aussi l'attente des experts soumis avant lui sur la même file (ADR 0015).

Sous-couches feed-forward (#54), même machine et même mesure : « experts partagés et FFN » passe de 19,0 à 16,7 ms par token,
le résiduel de 0,49 à 0,27 ms, la génération à 14,3 tokens/s.

Exactitude : sur le vrai modèle, une couche GDP calculée par le programme s'écarte de l'hôte d'au plus quelques ulp BF16 (somme
des carrés en float et non en double, ordre des additions) ; les feed-forwards sont le plus souvent identiques au bit près. Le
modèle amplifie ces écarts jusqu'à changer des tokens, comme il amplifie déjà ceux entre experts calculés par le CPU et par le
GPU (#118). Le CPU reste la référence ; on compare couche par couche ou sur le checkpoint synthétique, pas sur une génération.

Attention parcimonieuse (#55) : le cache FP8 d'une couche est écrit sur le périphérique, dans la mémoire de travail, pour au
plus `deviceCachePositions` positions (32 768 par défaut, comptées dans le budget de VRAM) ; l'hôte en garde une copie, que
le programme lui rend à la fin. Les points de reprise et les préfixes gardés restent donc ceux de l'hôte, les lignes
manquantes sont renvoyées au périphérique avant le programme suivant, et une conversation plus longue que le cache continue
sur le CPU. Sur le vrai modèle, l'attention parcimonieuse passe de 6,2 à 5,7 ms par token sous `dsa.topk`.

Token entier (#56), même machine et même mesure : 444 programmes pour 154 tokens (390 experts sur 42 840 n'étaient pas en
VRAM), 15,0 tokens/s contre 14,3 ; les mêmes douze premiers tokens. Les parties sont désormais des temps du périphérique, où
les experts routés (19,8 ms, attente du CPU comprise) ne recouvrent plus le mélangeur comme quand ils étaient soumis à part :
les chiffres par partie ne se comparent pas un à un à ceux des mesures précédentes. Deux points mesurés en route : un routeur
écrit pour une seule invocation coûtait trois fois les experts eux-mêmes, d'où la sélection par tout un groupe de travail ; et
lancer chaque produit dans les 45 arènes, pour que les autres sortent aussitôt, coûtait moins qu'on ne le craignait, les
dispatchs indirects les évitent néanmoins.

Un `vkCmdFillBuffer` au milieu d'un programme faisait perdre à MoltenVK les dispatchs qui le suivaient (sélection de
l'indexeur fausse sur macOS, sans erreur) : les programmes s'effacent leurs compteurs par un shader.
