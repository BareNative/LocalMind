# 0055. Attendre la copie des experts vers le cache, faute de gain mesuré à la recouvrir

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #199, #270

## Contexte

`storeExperts()` copie les experts admis dans le cache de la carte, puis attend la fence avant de rendre la main. #199
demande de recouvrir les transferts et le calcul, et de garder le chemin le plus simple quand cela ne rapporte rien.
Les compteurs de #270, sur le modèle réel, donnaient 16 % du temps bloqué sur les soumissions immédiates, dont ces copies.

Un prototype jetable a soumis les copies sans attendre, avec une puis deux tranches en vol, chacune avec son tampon de
commandes, sa fence et son tampon de transfert, et une barrière de part et d'autre de la copie. Mesure : NemoChonk Nano,
Radeon AI PRO R9700 (RADV), `--level quick`, routeur libre, une paire par variante, les deux bras identiques.

| Tranches en vol | Secondes par jeton (deux bras) | Attente immédiate, s | Durée des courses, s |
|---|---|---|---|
| 0 (actuel), avant | 0,462 et 0,456 | 5,1 et 4,9 | 32,3 et 31,2 |
| 1 | 0,453 et 0,453 | 4,7 et 4,7 | 30,9 et 31,0 |
| 2 | 0,452 et 0,455 | 3,7 et 3,7 | 30,7 et 30,9 |
| 0 (actuel), après | 0,458 et 0,460 | 4,9 et 4,9 | 31,1 et 31,3 |

Deux tranches retirent environ 1,2 s d'attente immédiate, mais la durée par jeton ne bouge que d'environ 1 %, moins que
l'écart observé entre deux bras identiques (jusqu'à 1,4 %). L'enregistrement mesuré augmente dans le même temps.

## Décision

Nous gardons la copie attendue. Le prototype n'est pas versé dans le dépôt.

## Alternatives écartées

- **Une ou deux tranches de copie en vol** : un anneau, des barrières et un mode synchrone forcé à maintenir pour un gain
  qui ne se distingue pas du bruit.

## Conséquences

La décision ne porte que sur les copies vers le cache d'experts, sur une machine, avec une file unique et des fences. Elle
ne dit rien de deux programmes en vol, des produits immédiats hors programme, des sémaphores de timeline ni d'une file de
transfert séparée, qui restent à essayer. Elle n'a pas vérifié les sorties du prototype bit à bit. À revoir si une mesure
sur une autre carte, ou avec une file de transfert, montre un gain.
