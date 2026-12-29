# 0150. Laisser de la mémoire partagée aux autres programmes

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #493

## Contexte

Une carte graphique séparée ne peut lire qu'une partie de la mémoire vive, que tous les programmes se partagent. Sous Linux, `amdgpu` en permet la moitié par défaut : 46,1 Gio sur une machine de 92 Gio. Le pilote y déplace aussi ce qui déborde de la mémoire de la carte.

L'arène de tous les experts de Mistral 5 Nano (ADR 0113) en prend 44,6 Gio, et le plan ne regardait que la mémoire vive libre. Pendant la lecture de prompts, l'usage a dépassé 46 500 Mio pour une limite de 47 199. Le 29 décembre 2026, le noyau a refusé 276 commandes faute de mémoire, dont celles de GNOME Shell : la session graphique s'est terminée, et les applications avec elle. L'usage n'était pas relevé à cet instant ; ces refus et les mesures faites ensuite désignent la même cause.

## Décision

- **LocalMind prend au plus ce que les autres programmes laissent de cette mémoire, moins une marge** : un huitième du total, et 4 Gio au moins. C'est la règle déjà suivie pour la mémoire vive.
- **Le plan réduit l'arène à cette borne**, et le dit dans une note. Si la borne ne suffit pas aux experts que la carte n'a pas, il n'y a pas d'arène pour la carte.
- **Le moteur relit l'usage et vérifie la même borne juste avant d'allouer.** L'arène prévue par le plan est réduite s'il le faut, tant qu'elle tient les experts que la carte n'a pas. Une arène plus grande demandée par `--expert-ram` reste dans la mémoire du processus, où la carte ne lit pas.
- Quand le pilote ne dit pas le total, rien n'est borné, comme avant.

## Alternatives écartées

- **Garder l'arène entière avec une marge plus petite** : il ne reste que 1,5 Gio, dont LocalMind emploie déjà environ 0,8 pour lire un prompt.
- **Prévenir sans borner** : le plan par défaut ferait encore tomber la session.
- **Retirer de l'arène les experts que la carte a déjà** : elle tiendrait en moins de la moitié, mais chaque éviction demanderait alors une écriture par le lien (ADR 0113). À étudier à part.

## Conséquences

- Avec la limite par défaut du pilote, l'arène de Nano passe de 44,6 à environ 40 Gio sur cette machine. Elle ne tient plus tous les experts : le drafter n'est pas chargé (ADR 0122), et la carte ne garde plus les experts qu'elle lit. **La génération est plus lente** ; les mesures sont dans l'ADR 0151, qui en rend l'essentiel.
- Une limite plus haute rend l'ancien plan. Avec `amdgpu`, elle vient du paramètre `pages_limit` du module `ttm`, en pages de 4 Kio ; il en faut environ 52 Gio pour Nano. LocalMind ne le change pas.
- L'usage est relu au chargement, pas ensuite. Un autre programme qui prendrait ensuite plus que la marge n'est pas prévu.
