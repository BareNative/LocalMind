# 0012. LocalMind exécute quelques outils intégrés, en lecture seule, après approbation

- **Statut** : acceptée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #72, #27

## Contexte

Le modèle sait appeler des fonctions (#32, #71). L'interface montrait ces appels sans les exécuter, et le ticket #27 laissait la
question ouverte : LocalMind doit-il les exécuter, ou laisser ce soin au client de l'API ? Les arguments d'un appel sont écrits
par le modèle, donc influencés par tout ce qu'il a lu : un fichier ou une page peut lui dicter un appel. L'exécution touche
à la machine de l'utilisateur.

## Décision

- LocalMind exécute **un petit jeu fixe d'outils écrits en C++**, et aucun autre : `current_date_time`, `list_directory`,
  `read_file`. Aucun n'écrit, ne lance de programme ni n'ouvre de connexion.
- Les outils de fichiers ne voient **qu'un dossier, donné au lancement** (`--tools-dir`) ; sans lui seule la date est proposée.
  Un chemin absolu ou contenant `..` est refusé avant tout accès au disque, et **aucun lien symbolique ni jonction n'est suivi**,
  même pour savoir ce qu'il désigne (sous Windows, regarder une cible réseau ouvre une connexion). Un fichier absent et un
  chemin refusé reçoivent la même réponse.
- Les résultats sont bornés (64 Kio d'un fichier texte UTF-8, 200 noms d'un dossier) ; seuls les fichiers ordinaires sont lus.
- **Chaque appel est approuvé ou refusé par l'utilisateur**, un par un. Les services gardent l'appel tel que le modèle l'a
  écrit : la page ne fait que le désigner, et une seule fois. Un refus est dit au modèle.
- Rien n'est exécuté quand le serveur écoute au-delà de la machine locale : l'interface n'a pas de jeton d'accès.
- L'API HTTP ne change pas : un client reçoit les appels et exécute les siens.

## Alternatives écartées

- **Ne rien exécuter** : l'épique #27 veut suivre et mener une conversation avec outils depuis l'interface, sans client à écrire.
- **Des commandes déclarées par l'utilisateur** (un programme par outil) : un appel approuvé ferait tout ce que fait le
  programme, et les arguments du modèle deviendraient des entrées à assainir pour chacun. À reprendre dans une ADR si le besoin
  vient, avec MCP parmi les options.
- **Approuver une fois par conversation, ou par outil** : la lecture d'un fichier peut dicter l'appel suivant ; chaque chemin doit être vu.

## Conséquences

- Aucune dépendance nouvelle, et un comportement identique sur Linux, Windows et macOS.
- Ce que le modèle lit dans le dossier entre dans la conversation, secrets compris : le choix du dossier est celui de l'utilisateur.
- Un lien placé dans le dossier ne sert à rien, même s'il pointe à l'intérieur.
- Un autre programme local qui remplacerait un fichier par un lien entre la vérification et la lecture pourrait sortir du dossier : il a déjà les droits de l'utilisateur.
- Sur une machine partagée, l'interface est ouverte aux autres comptes locaux, comme le reste de LocalMind : ne donner `--tools-dir` que si cela convient.
