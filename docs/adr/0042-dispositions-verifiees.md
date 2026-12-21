# 0042 — Décrire et vérifier les vues de poids à un seul endroit

- **Statut :** proposée
- **Date :** 2026-12-21

## Contexte

Les mêmes octets de poids sont lus depuis un fichier, une arène hôte et des arènes de GPU, et le seront par d'autres backends
(ADR 0037). Chaque étape a ses propres contraintes d'alignement, et les tailles y sont des produits de dimensions lues dans des
fichiers, puis réduites à des mots de 32 bits dans les shaders. Un débordement ou une dernière transaction qui sort du tampon ne
se voit pas : le résultat est faux, ou le pilote plante.

## Décision

Un module pur, `lm.layout`, porte l'arithmétique vérifiée (un résultat qui ne tient pas est refusé, jamais tronqué), les tranches
d'octets, la fenêtre alignée d'une lecture de fichier, et la disposition d'une matrice : plan des données et plan des échelles,
pas entre les lignes, queue que la dernière transaction atteint. La validité se juge sur l'adresse effective (base plus décalage),
avec l'alignement et la largeur d'accès que donne celui qui lit.

Les octets du checkpoint ne changent pas. Une disposition à lignes complétées n'est qu'une copie (`repack`), dont le remplissage
est nul : code et échelle nuls valent zéro dans tous les formats.

## Alternatives écartées

- **Des contrôles dans chaque consommateur** : c'est ce qui existait ; chaque backend les aurait réécrits, différemment.
- **Ne garder que des vues déjà alignées en convertissant au chargement** : copie et mémoire payées même quand la vue compacte
  convient, et une référence qui ne lit plus les octets du fichier (ADR 0004).

## Conséquences

Un nouveau format ou un nouveau backend décrit sa disposition et ses contraintes au lieu de recalculer des tailles. Les cas de
refus se testent sans GPU. Les chemins existants sont branchés sur ce module au fil des changements de #197.
