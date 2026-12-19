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

## Conséquences

Une étape nouvelle demande un noyau CPU, un shader et les plages qu'il lit et écrit ; une plage fausse donne un résultat faux
sans erreur sur certains pilotes, d'où la comparaison avec le CPU, aussi sur lavapipe en CI. La mémoire de travail et les
réserves sont prises sur la VRAM, donc sur le cache d'experts.
