# 0191. Calculer les matrices arrondies du tronc par Metal

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #580 ; suit l'[ADR 0190](0190-compter-le-tronc-arrondi-en-memoire-unifiee.md)

## Contexte

Seul Vulkan savait calculer avec les matrices que LocalMind arrondit sur huit ou six bits (ADR 0120, 0173). Par Metal, le tronc et la
tête de Mistral 5 Nano gardaient leurs matrices BF16 : 5,5 Gio au lieu de 2,9 ou 2,2. Sur un Mac de 16 Go, elles ne tiennent pas à côté
des autres programmes.

## Décision

- Un contexte du périphérique à flux déclare `wholeNumbers` quand il a ces produits. **Metal le fait** ; HIP, CUDA et Direct3D 12 non.
- Quatre noyaux : un vecteur, ou des tuiles de 8 lignes × 4 vecteurs (ADR 0073), sur huit et sur six bits. Un jeton a **les mêmes bits
  seul ou parmi d'autres**.
- Sur huit bits, ce sont les noyaux FP8 avec une autre lecture du code : ils donnent aussi les bits des mêmes nombres en BF16, comme
  `addMatrixWhole8()` le demande. Sur six bits, rien ne le demande : les codes se lisent par seize, dans un ordre à eux.
- Sur six bits, la valeur automatique reste non : le gain relevé sur le M2, un sixième du temps par jeton, ne vaut pas
  de changer les réponses sans qu'on le demande.

## Mesures

MacBook Air M2, 16 Go, Mistral 5 Nano, prompt de 36 jetons, 24 jetons au plus, température 0, sans tête MTP, plan de l'ADR 0190. Un essai
par ligne, aucun job de CI sur la machine ; d'autres programmes étaient ouverts.

| API | Bits | Chargement | Premier jeton | Par jeton (médiane) |
|---|---:|---:|---:|---:|
| Vulkan | 8 | 20 s | 41,6 s | 1,33 s |
| Vulkan | 6 | 20 s | 17,6 s | 0,64 s |
| Metal | 8 | 14 s | 9,8 s | 0,54 s |
| Metal | 6 | 14 s | 7,8 s | 0,46 s |

Le premier jeton est compté depuis la fin du chargement. Avant les ADR 0190 et 0191, Metal prenait 7,7 s par jeton et 30 s jusqu'au
premier. Les trois courses allées au bout ont donné le même texte ; celle de Vulkan sur huit bits, arrêtée avant la fin, en a donné le début.

## Alternatives écartées

- **Lire aussi les codes de huit bits par seize** : 0,43 s par jeton à l'essai, mais d'autres bits que ceux des mêmes nombres en BF16. Un
  scénario du moteur l'a refusé.
- **Décoder en BF16 au chargement** : la place est justement ce qui manque.
- **Ajouter ces noyaux à HIP, CUDA et Direct3D 12 en même temps** : rien ne permet de les mesurer ici.

## Conséquences

- Le réglage « Attention et tête sur un octet », actif par défaut, vaut maintenant aussi par Metal : ses réponses changent un peu, comme
  celles de Vulkan auparavant. `--whole-trunk off` rend les valeurs du modèle.
- Une seule puce a été mesurée.
