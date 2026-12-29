# 0094. Montrer ce que le modèle calcule dans un panneau détachable, qui interroge les services

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #349 ; suite de l'ADR 0086, exception à l'ADR 0002

## Contexte

La sonde de l'ADR 0086 garde, pour chaque token, les experts choisis et la norme de chaque flux du résiduel. #349 demandait où les montrer : dans la fenêtre,
ou dans un outil séparé. La réponse est un panneau, que l'utilisateur peut détacher dans une seconde fenêtre.

Les panneaux se détachaient avec `window.open`, que la fenêtre native bloque. Et la sonde ralentit la génération de 2,5 % : elle ne doit tourner que quand
quelqu'un regarde.

## Décision

- **Un panneau « Modèle », à côté des autres.** Il montre une grille des couches par les experts, avec les experts du token choisi et la part des tokens qui
  emploient chacun, puis la norme de chaque flux le long des couches. Les mêmes valeurs se lisent en texte.
- **Tous les panneaux se détachent par le service de fenêtres de WebFront**, et par `window.open` dans un navigateur. La fenêtre détachée demande l'état du
  panneau à la page qu'il quitte ; la demande passe par les services, car deux fenêtres natives ne se voient pas.
- **L'observation est un choix de l'utilisateur**, éteint au départ. Il vaut pour toutes les fenêtres de l'interface.
- **La page demande, les services ne poussent pas.** Chaque demande donne le dernier numéro de token connu et reçoit la suite, 128 tokens au plus. Une
  demande vaut aussi pour dix secondes d'observation : passé ce délai sans demande, la requête suivante se fait sans sonde. Une fenêtre fermée ou
  perdue n'a donc rien à défaire.
- **La sonde n'est posée ou retirée qu'entre deux générations**, comme le moteur le demande. Une vue ouverte pendant une réponse commence à la
  suivante, et le dit.
- **Les chiffres traversent le pont en tableaux typés**, et non en JSON. C'est la seule fonction de la façade dans ce cas.

## Alternatives écartées

- **Un outil séparé qui lit un enregistrement** : il ne montre rien en direct, et demande un format de plus.
- **Diffuser chaque token à toutes les pages** : environ 3 Kio par token avec Nano, reçus aussi par les pages qui ne regardent pas, et rien pour savoir
  qu'une vue est partie.
- **Observer en permanence** : 2,5 % de vitesse pour un panneau que l'on ouvre de temps en temps.
- **Un canal du navigateur (`BroadcastChannel`) entre les fenêtres** : il n'est pas garanti entre deux vues natives.

## Conséquences

- Aucun texte n'est montré ni transmis : un token n'y a que sa position (ADR 0008).
- Le moteur dense n'a pas de sonde. Le panneau le dit après la première requête.
- L'espace latent (projection, lecture par la tête après chaque couche) reste à faire. Il demandera les états cachés, que la sonde ne garde pas.
