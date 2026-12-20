# 0031. Garder par modèle les réglages choisis à la main, et les appliquer à chaud quand c'est possible

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #87, #92

## Contexte

Les réglages sont déclarés (ADR 0028), mesurés (ADR 0029) et choisis automatiquement (ADR 0030). L'utilisateur doit pouvoir
les lire, en fixer un, et revenir à l'automatique en un geste. Ce qui convient à un modèle ne convient pas à un autre : la mémoire
accordée au GPU d'un modèle de 7 Md de paramètres ne dit rien de celle d'un modèle de 95 Md.

## Décision

- Un choix à la main est gardé **par modèle** dans `<dossier de données>/settings/<modèle>.json` : l'objet `{id: valeur}`, écrit
  à côté puis renommé. Une entrée qu'une autre version ne connaît pas est ignorée.
- L'ordre de priorité d'un chargement : ce que la requête nomme, puis ce que l'utilisateur a choisi à la main, puis le choix
  mesuré (ADR 0030, sous ses conditions), puis le plan. « Automatique » retire l'entrée : c'est un seul geste, par réglage ou
  pour tous.
- Les réglages qui n'ont pas besoin d'un chargement (fils, taille des paquets du prompt, longueur du brouillon) s'appliquent au
  moteur chargé aussitôt. Les autres sont gardés et signalés « en attente d'un rechargement », avec un bouton qui recharge.
- La liste que le panneau lit dit pour chaque réglage : son mode et sa source (à la main, demandé, mesuré, automatique), la valeur
  en usage ou celle de la prochaine charge, ce que la dernière recherche en a mesuré, essais perdants compris, et pourquoi il est
  indisponible. Un choix qui dépasse la mémoire d'un GPU ou de la machine, ou que le plan ne fait pas tenir, est signalé.
- Le panneau est dessiné sur la partie de la machine qu'un réglage touche, avec une illustration originale par réglage dans
  `ui/icons.svg`, qui suit les thèmes clair et sombre ; chaque illustration est décorative, le texte à côté la dit.

## Alternatives écartées

- **Un seul fichier de réglages pour tous les modèles** : un réglage de mémoire d'un modèle s'appliquerait à un autre.
- **Tout recharger à chaque changement** : une dizaine de secondes pour un réglage de fils.
- **Refuser les valeurs qui ne tiennent pas** : l'utilisateur sait parfois ce que la machine peut faire de plus que le plan ; on
  l'avertit, on ne l'empêche pas.

## Conséquences

Un chargement lit un petit fichier de plus. Un réglage choisi à la main sur un modèle supprimé reste dans le dossier de données.
