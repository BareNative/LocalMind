# 0014. Garder un profil d'usage des experts d'une session à l'autre

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #4

## Contexte

Le moteur compte combien de fois chaque expert (couche, expert) est choisi, puis oublie ces comptes au déchargement. Le
planificateur estimait la part des lectures servie par chaque niveau par une loi de puissance, faute de mesure.

## Décision

Au déchargement du modèle, les comptes de la session sont ajoutés à un profil par modèle, dans le dossier de données
(`profiles/<owner>--<name>.json`). Avant l'ajout, ce qui y était est multiplié par `2^(-s / 10^6)`, où `s` est le nombre de
sélections de la session : le passé pèse deux fois moins après environ 3 600 tokens de Mistral 5 Nano (280 sélections par token),
et une session de quelques tokens ne l'efface pas.

Le planificateur prend dans ce profil la part des sélections qu'ont reçue les experts les plus demandés, dès qu'il a vu en moyenne
dix sélections par expert ; sinon il garde sa loi de puissance. Les caches d'experts du moteur partent du profil, ramené au poids
d'environ 200 tokens : une nouvelle charge de travail le dépasse vite.

Au chargement, les caches sont remplis d'après le profil : la mémoire du GPU avec les experts les plus demandés, puis la mémoire
du système (arène, ou cache de pages quand les fichiers sont projetés) avec les suivants. L'interface le fait en tâche de fond,
par lots de 32 experts, entre lesquels toute requête passe devant : le modèle est utilisable tout de suite. `--run`, qui n'a
qu'une requête, remplit les caches avant elle.

## Alternatives écartées

- Décroissance selon la date : une machine éteinte un mois n'a pas changé d'usage.
- Décroissance fixe par session : une question de dix tokens pèserait autant qu'une longue conversation.
- Un format binaire : le fichier fait quelques centaines de Kio et se lit à l'œil en JSON.

## Conséquences

Le plan reflète l'usage réel. Un profil bâti sur peu de texte, ou sur un seul sujet, promet plus de lectures servies qu'une autre
charge n'en aura. Le profil dit quels experts un modèle a utilisés, ce qui dépend des textes traités : il reste sur la machine,
comme le reste du dossier de données. Deux processus qui déchargent en même temps : le dernier l'emporte.

## Mesures

Ryzen 9 3900X, Radeon AI PRO R9700, Mistral 5 Nano, profil de deux sessions de 600 tokens, `--run` à température 0.

| | sans profil | cache pré-rempli |
| --- | --- | --- |
| 64 premiers tokens générés | 8,5 tokens/s | 12,2 à 12,4 tokens/s |
| 400 tokens générés | 9,7 à 10,2 tokens/s | 11,5 à 12,0 tokens/s |
| Lecture du prompt | 7,4 à 7,9 tokens/s | 14,6 à 15,2 tokens/s |
| Lectures servies par le GPU sur 64 tokens | 62 % | 95 % |
