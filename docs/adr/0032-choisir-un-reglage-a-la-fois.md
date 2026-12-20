# 0032. Choisir les réglages un à la fois, et seulement quand l'écart dépasse la dispersion

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #87, #91

## Contexte

Le benchmark sait mesurer des configurations (ADR 0029) et les garde. Il reste à trouver la plus rapide sans essayer toutes les
combinaisons : une dizaine de réglages à deux ou trois valeurs en feraient des milliers, à des dizaines de secondes chacune.

## Décision

- **Une recherche gloutonne, réglage après réglage**, dans l'ordre de la liste (ADR 0028) : le périphérique, les fils, la
  lecture anticipée, le brouillon, puis les chemins du GPU. Chaque valeur gardée l'est pour les essais suivants.
- Seules les valeurs que la liste déclare sont essayées, jamais celles d'un réglage qui change les résultats.
- Une valeur n'est gardée que si elle est **nettement** plus rapide : sa course la plus lente bat la plus rapide de la
  configuration gardée, et le gain médian dépasse 2 %. Deux ou trois courses peuvent se resserrer par hasard.
- La vitesse jugée est celle que le réglage touche : la lecture du prompt, la génération, ou un échange type (1000 tokens lus,
  500 générés) pour ce qui agit sur les deux. Les fils de la lecture du prompt sont un réglage à part de ceux de la génération.
- Une configuration dont la première course est plus de 25 % sous la plus lente gardée est abandonnée.
- Le choix est rangé avec le résultat du benchmark, avec pour chaque valeur ce qu'elle remplace, le gain mesuré et la raison.
  Un chargement l'applique **sous** ce qui est demandé : ce que l'utilisateur fixe l'emporte.
- Les réglages donnés à la recherche restent fixes, et son choix ne vaut que pour un chargement qui les demande aussi.
- Il n'est appliqué que sous les conditions où il a été mesuré (périphérique, contexte, mémoire accordée, arithmétique) et tant
  qu'il n'est pas périmé (machine, pilote, modèle, version). Sinon l'estimation du plan de placement reste seule.

## Alternatives écartées

- **Toutes les combinaisons** : des heures pour un modèle de taille moyenne.
- **Une recherche aléatoire ou un modèle de substitution** (bayésien) : davantage de code pour une dizaine de réglages presque
  indépendants, et une raison moins facile à dire à l'utilisateur.
- **Garder toute médiane plus rapide** : le bruit d'une machine au travail ferait changer les réglages d'un benchmark à l'autre.
- **Appliquer les valeurs d'une autre condition** : rien ne dit qu'elles y gagnent.

## Conséquences

Deux réglages qui ne gagnent qu'ensemble ne sont pas trouvés. Un gain réel plus petit que la dispersion est ignoré : sur une
machine chargée, le choix est plus prudent. La mémoire que le plan accorde au modèle (VRAM, arène) n'est pas cherchée.
