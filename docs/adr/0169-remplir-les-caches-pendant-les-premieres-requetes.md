# 0169. Remplir les caches pendant les premières requêtes

- **Statut** : proposée
- **Date** : 2026-12-30
- **Tickets et PR liés** : #403 ; complète l'ADR [0156](0156-precharger-aussi-les-experts-sans-historique.md)

## Contexte

Dans l'interface et l'API, un modèle est prêt avant que les caches d'experts soient pleins : le remplissage continue en tâche de fond et laisse la place aux requêtes. Il s'arrêtait donc dès la première question et pendant toute la réponse. Chaque expert absent était alors lu sur le disque au moment où une passe le demandait, en l'arrêtant. Qui posait sa question dès le chargement voyait trois réponses lentes : 16, 28 puis 51 jetons/s, contre 85 à 90 ensuite. Nos comparaisons ne le montraient pas : elles laissent les serveurs se reposer 20 s.

## Décision

Quand la carte lit dans l'arène les experts qui lui manquent, que l'arène et le cache ont ensemble une place pour chacun, et que l'arène tient au moins quatre blocs d'experts (ceux qui sont en cours de lecture n'y laissent pas leur place aux passes) :

- **Avant le prompt**, la requête apporte d'un trait ce que le cache de la carte peut tenir, les plus utilisés d'abord. Elle s'arrête au bout de 6 s, pour qu'un disque lent ne fasse pas attendre une minute.
- **Entre deux passes de la réponse**, elle demande la suite par lots de 64 experts, deux à la fois, sans jamais attendre le disque.
- **Ces lots ne retiennent aucune place de l'arène.** Une passe peut échanger un expert dès qu'il est lu ; retenu, il ferait échouer cet échange et la réponse avec. Un expert parti entre-temps n'est pas redemandé.

Une exécution enregistrée ou rejouée n'est pas concernée : elle ne doit pas dépendre du moment où une lecture se termine. Ailleurs, rien ne change, pour les raisons de l'ADR 0156.

## Mesures

Ryzen 9 3900X, Radeon AI PRO R9700, disque NVMe, Mistral 5 Nano, API, 256 jetons, avec un profil d'usage. Question posée dès que le serveur est prêt, une course par case ; deux pour les prompts courts après. Les textes sont les mêmes.

| Requête après le chargement | Premier jeton avant | Après | Génération avant (jetons/s) | Après | Réponse entière avant | Après |
|---|---:|---:|---:|---:|---:|---:|
| 1re, 58 jetons | 3,9 s | 5,7 à 6,0 s | 16,4 | 38 | 19,4 s | 12,6 s |
| 2e, 56 jetons | 0,9 s | 0,4 s | 27,6 | 87 | 10,2 s | 3,3 s |
| 3e, 57 jetons | 0,6 s | 0,4 s | 51,1 | 87 | 5,6 s | 3,3 s |
| 1re, 11 439 jetons | 15,1 s | 12,4 s | 53,9 | 70,4 | 19,8 s | 16,0 s |

Le premier jeton de la première question varie : 3,9 à 5,3 s sans remplissage préalable selon les courses, 5,5 à 6,3 s avec.

## Alternatives écartées

- **Tout charger avant le prompt** : la première réponse va à 87 jetons/s et finit un peu plus tôt (10,8 à 11,6 s), mais son premier jeton attend 8,1 à 8,7 s.
- **Seulement entre deux passes** : les passes attendent alors derrière le remplissage, et la première réponse reste à 13 jetons/s.
- **Des lots de 16 ou 32 experts** : 16 laissent la première réponse à 34 jetons/s ; 32 font presque aussi bien que 64.
- **Ne déclarer le modèle prêt qu'une fois tout chargé** : l'attente serait la même pour qui se presse, et plus longue pour les autres.

## Conséquences

- Le premier jeton de la toute première question courte vient jusqu'à deux secondes plus tard ; la réponse entière finit bien plus tôt.
- La limite de 6 s et les lots de 64 ont été choisis sur une seule machine. Sur un disque plus lent, la limite coupe le remplissage, qui se poursuit pendant la réponse.
