# 0197. Tenir plusieurs conversations sans rien prendre à une seule

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #599 ; complète les ADR [0149](0149-garder-les-conversations-quittees.md) et [0176](0176-garder-plus-de-positions-sur-la-carte.md)

## Contexte

Le moteur tenait une seule conversation : les demandes qui arrivent ensemble sont servies l'une après l'autre. Calculer dans une même passe les jetons de
plusieurs conversations demande d'abord que leurs états existent en même temps. Sur la carte, un état est fait de 32 Mo de mémoires récurrentes et de
660 octets par position et par couche d'attention.

Une condition s'impose : une conversation seule ne doit rien perdre, ni vitesse ni place pour les experts.

## Décision

**Le moteur tient jusqu'à quatre conversations, dont une en service.** Tout ce qu'il fait porte sur celle-là. Changer de conversation échange ce qui lui appartient,
sans copier ses caches.

**Ce que demande une deuxième conversation est pris à ce qui est déjà réservé :**

- **Ses mémoires récurrentes attendent dans une des sept copies** que la génération garde pour annuler les brouillons refusés. Une passe de *n* jetons pour *c*
  conversations demande *n − c* annulations et *c − 1* états rangés, soit *n − 1* copies en tout : les sept suffisent à huit jetons. Sans copie libre, l'état attend en mémoire
  vive.
- **Les positions des caches d'attention sont partagées** : chacune garde celles qu'elle remplit et reçoit une part égale du reste. Le partage est refait quand une conversation
  s'ouvre ou se ferme, et quand celle en service va manquer de place, si elle y gagne assez. Les lignes déplacées sont renvoyées depuis la mémoire vive, qui les a toutes.

Seule, une conversation garde toutes les copies et toutes les positions, et suit le même chemin qu'avant.

## Alternatives écartées

- **Réserver au chargement un état par conversation** : chacun prendrait de la place aux experts, que toute réponse paierait.
- **Agrandir la mémoire de travail à l'arrivée d'une deuxième conversation** : il faudrait reprendre des emplacements d'experts et recopier la mémoire entière.
- **Passer par les conversations quittées (ADR 0149)** : elles repartent du dernier prompt, pas du milieu d'une réponse, et leurs caches sont copiés.

## Conséquences

- Chaque conversation reçoit les bits qu'elle reçoit seule, tant que toutes tiennent dans les positions de la carte. Au-delà, l'attention de celle qui dépasse se calcule sur le
  processeur, comme pour une conversation trop longue : plus lentement, et avec d'autres arrondis. Ces arrondis peuvent changer
  les positions que l'attention creuse choisit, et donc les scores. Quand il ne reste que quelques positions, elles vont d'abord à la conversation qui écrit.
- Chaque conversation de plus retire une copie aux annulations : une passe plus longue que ce qui reste les fait passer par la mémoire vive.
- Un programme enregistré d'avance ne vaut que pour une conversation et pour la place de ses lignes : changer l'une ou l'autre l'oublie.
- L'API sert toujours les demandes l'une après l'autre : cette décision ne fait que le permettre.
