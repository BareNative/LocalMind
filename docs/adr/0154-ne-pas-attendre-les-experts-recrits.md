# 0154. Ne pas attendre les experts que la carte récrit

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète les ADR [0113](0113-garder-sur-la-carte-les-experts-qu-elle-vient-de-lire.md) et [0119](0119-faire-les-comptes-pendant-que-la-carte-calcule.md)

## Contexte

Après une passe, la carte range dans son cache les experts qu'elle vient de lire. Celui qui laisse sa place est récrit dans l'arène si elle ne l'a pas, et l'hôte attendait alors la fin des copies. Avec une arène de tous les experts, cela n'arrivait pas. Depuis que l'arène peut en manquer (ADR 0151, 0153), cela arrive à presque chaque passe : 1,8 ms en moyenne passées dans cet appel.

## Décision

- **`Device::keepExperts` n'attend plus jamais.** Les programmes qui suivent sur la file commencent par une barrière, et les autres travaux de la carte attendaient déjà ces copies.
- **L'hôte attend, par `Device::awaitKept`, avant de demander des experts à l'arène** : c'est le seul moment où il peut lire un bloc ou le remplacer par une lecture du disque.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, 700 jetons, deux courses en alternance pour la prose, une pour le code :

| Prompt | Avant (jetons/s) | Après |
|---|---:|---:|
| Prose, 2 077 jetons | 83,4 ; 83,0 | 84,7 ; 84,5 |
| Code, 2 077 jetons | 82,2 | 82,2 |

Les textes sont les mêmes. L'attente disparaît de l'appel, mais une partie se retrouve plus loin : la carte fait toujours ces copies, et le programme suivant passe après elles.

## Alternatives écartées

- **Deviner les experts absents pour les copier d'avance** : simulé sur deux textes enregistrés, d'après les experts du jeton ou de la couche d'avant. Avec 30 copies par jeton, on ne trouve que 14 à 27 % des absents, qui sont 9 à 11 par jeton.

## Conséquences

- Une erreur de la carte pendant ces copies n'apparaît qu'au travail suivant.
