# 0008. Historique des requêtes en mémoire, exporté à la demande

- **Statut** : acceptée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #70, #27

## Contexte

L'interface suit une requête en direct (phases, jetons réutilisés et recalculés, lectures du cache d'experts). Pour comparer
deux requêtes, ou vérifier plus tard qu'une requête rejouée donne le même résultat, il faut garder une trace de celles qui
viennent de passer, et pouvoir la sortir de l'application (JSONL, un document par ligne). Cette trace contient, selon ce qu'on
y met, les conversations : des données personnelles que l'utilisateur n'a pas demandé à conserver. Le ticket #27 pose la
question de la conservation sur disque et propose de la laisser désactivée par défaut.

## Décision

- L'historique vit **en mémoire seulement** : les 50 dernières requêtes, qu'elles viennent de l'interface ou de l'API HTTP. LocalMind n'en écrit rien sur le disque ; il disparaît avec le processus.
- Chaque enregistrement garde la chronologie (phases et durées), le prompt (jetons, réutilisés, recalculés), des échantillons du cache d'experts et le résultat. Les **messages et ce que le modèle a dit n'en sortent que si l'utilisateur le demande** : la case « avec les conversations » de l'export, désactivée par défaut, ou `includeText` dans l'appel.
- L'export est un appel (`exportHistory`) dont l'interface fait un fichier téléchargé : c'est l'utilisateur qui choisit où le texte va.

## Alternatives écartées

- **Conserver sur disque, par défaut ou en option** : il faudrait un emplacement, une purge, un chiffrement éventuel, et le risque de laisser des conversations à l'insu de l'utilisateur. Rien dans le besoin actuel ne l'exige ; une ADR qui remplace celle-ci le décidera si le besoin vient.
- **Ne garder que les chiffres, jamais le texte** : cela interdit de rejouer une requête, ce que le ticket #27 veut permettre.
- **Un journal de l'API HTTP seulement** : le suivi doit voir aussi les requêtes de la conversation, et les deux passent par la même génération.

## Conséquences

- Fermer l'application efface l'historique : l'export est le moyen de le garder.
- Le texte occupe la mémoire du processus (50 requêtes, bornées par la longueur de contexte).
- Un client de l'API HTTP n'a pas accès à l'historique : seul l'interface l'appelle.
