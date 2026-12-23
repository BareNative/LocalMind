# 0077. Ouvrir le pilote CUDA à l'exécution, et embarquer ses noyaux déjà compilés

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #201, #194

## Contexte

Le backend CUDA (#201) ne doit rien changer pour qui n'a pas de carte NVIDIA, ni pour qui a la carte sans le kit de développement.
C'est la contrainte de HIP ([ADR 0060](0060-ouvrir-le-runtime-hip-a-l-execution.md)), mais deux faits diffèrent :

- L'API est dans le **pilote**, présent sur toute machine qui a la carte. Le compilateur (`nvrtc`) est dans le kit, que
  l'utilisateur n'a en général pas.
- Un code compilé vaut pour toute une génération de cartes : celui de `sm_80` s'exécute sur `sm_89`. Il vaut aussi pour tout pilote de la même
  version majeure, ou d'une plus récente.

Essai sur une RTX 4060 Ti (`sm_89`) dont le pilote prend en charge CUDA 13.4, avec le kit 13.5 :

| Forme du noyau | Chargement |
|---|---|
| PTX, le code intermédiaire | refusé : `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` |
| Code compilé pour `sm_80` ou `sm_89` | accepté |
| Code compilé pour `sm_75` | refusé : `CUDA_ERROR_NO_BINARY_FOR_GPU` |

## Décision

- L'option est `-DLOCALMIND_CUDA=ON`, désactivée par défaut, sous Linux et Windows. Sans les en-têtes, elle se désactive avec un message.
- Le pilote (`nvcuda.dll`, `libcuda.so.1`) est ouvert au premier usage. L'exécutable n'est lié à aucune bibliothèque de NVIDIA.
  Sous Windows, il n'est cherché que dans le dossier du système.
- Les noyaux sont compilés **pendant la construction**, une fois par génération de cartes, et embarqués.
- Une carte d'avant Turing (capacité 7.5) est refusée : CUDA 13 ne compile plus pour elle, et elle n'a pas les produits d'octets groupés.
- Un pilote d'une version majeure plus ancienne que les en-têtes est refusé, avec la raison (`localmind --cuda`).
- Une carte vue par CUDA est réunie à celle que Vulkan montre par son adresse PCI (ADR 0044).

## Alternatives écartées

- **Compiler sur la machine avec `nvrtc`**, comme HIP le fait : il faudrait demander le kit à l'utilisateur, ou livrer la bibliothèque
  (plusieurs dizaines de mégaoctets) avec LocalMind.
- **Embarquer du PTX** : un pilote plus ancien que le kit le refuse, même dans une seule version mineure.
- **Lier la bibliothèque du pilote** : l'exécutable ne démarrerait plus sans lui.

## Conséquences

Construire avec CUDA demande le kit ; utiliser le résultat ne demande que le pilote. Une génération de cartes plus récente que le
kit n'a pas de noyau : il faut reconstruire. Les en-têtes de NVIDIA ne sont ni copiés dans le dépôt, ni redistribués.
