# 0027. En mémoire unifiée, garder une arène aux experts, puis donner au GPU ce qui tient

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #68

## Contexte

En mémoire unifiée, le tronc sur le GPU, le cache d'experts du GPU et l'arène des experts lus sur le SSD puisent dans le
même budget. Le planificateur servait l'arène en dernier, et l'application la retranche de ce que le moteur peut prendre sur
le GPU. Mistral 5 Nano sur un MacBook Air M2 de 16 Go, génération de 200 tokens, avant ce changement :

| Mémoire disponible | Plan par défaut | Avec `--expert-ram 1` |
|---|---|---|
| 8,3 Gio : le tronc ne tient pas | arène d'environ 1 500 experts, 2 Mo sur le GPU : 0,12 token/s | 4,4 Go sur le GPU : 0,91 token/s |
| 10,4 Gio : le tronc tient | arène de 10 experts, 7,6 Go sur le GPU : 0,43 token/s | 6,4 Go sur le GPU : 0,84 token/s |

## Décision

En mémoire unifiée, dès que des experts restent sur le SSD, le planificateur garde 1 Gio à leur arène avant de remplir le
cache d'experts du GPU. Quand le tronc ne tient pas en entier, il réserve au GPU la partie qui tient, avant les experts.

Après ce changement, avec les réglages par défaut et un tronc qui tient dans le budget : 0,86 token/s. Le cas du tronc trop
grand n'a pas été remesuré avec ce code ; un test du planificateur le couvre.

## Alternatives écartées

- **Ne plus retrancher l'arène du budget du GPU** : les deux puisent dans la même mémoire, et le dépassement avait bloqué la
  génération sur cette machine.
- **Choisir la taille de l'arène à partir des débits mesurés** : le débit effectif du GPU n'est pas mesuré (ADR 0024).

## Conséquences

Une petite machine à mémoire unifiée garde moins d'experts, ou moins de tronc, sur son GPU. La taille de 1 Gio n'a été
comparée qu'à celles que donnait le plan ; d'autres valeurs restent à mesurer, comme des machines de 24 à 64 Go. Les cartes à
mémoire propre ne changent pas.
