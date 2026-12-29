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

Côté Vulkan, une arène n'est jamais plus grande que ce qu'une liaison prend, et les adresses d'un programme se calculent sur
64 bits avant d'être réduites aux mots des shaders. Les tampons que l'hôte projette **préfèrent** la mémoire cohérente sans
l'exiger : sur une mémoire qui ne l'est pas, ce que l'hôte écrit est vidé avant la soumission et ce qu'il lit est invalidé après
la clôture, par atomes entiers (`atomRange`, `nonCoherentAtomSize`). Chaque soumission qui rend des données à l'hôte se termine
par une barrière vers lui, que la norme demande même en mémoire cohérente. La norme garantit un type cohérent et les cartes
courantes n'offrent que lui : ce chemin se teste en le forçant (`compute::HostMemory::flushed`, `LoadOptions::flushHostMemory`),
ce qui vérifie les plages et l'ordre, pas le comportement d'une mémoire réellement non cohérente.

Les tampons temporaires des sous-couches de Mistral 5 sont pris dans une arène propre au moteur (`lm.scratch`) au lieu d'être
alloués à chaque jeton : bornée (256 Mio, davantage pour un modèle très large) sur ce qui est tenu à la fois, alignée sur 64 octets, rendue par cadres emboîtés et remise à zéro à chaque prise.
Son pic, ce que l'alignement y ajoute et ce qu'elle garde réservé sont dans les statistiques du moteur. Les tampons qui passent
au fil d'aide (experts routés) restent des vecteurs : leur propriétaire change de fil.
