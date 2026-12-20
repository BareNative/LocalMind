# 0023. Nommer chaque place d'une image par un id au-delà du vocabulaire

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #11, #63

## Contexte

Une image occupe dans le prompt des jetons `[IMG]` tous identiques ; ce qui la distingue est le vecteur que la tour vision
donne pour chacun. Or le moteur compare des ids de jetons pour reprendre une conversation, restaurer un point de reprise ou un
préfixe gardé : deux images de même taille y seraient prises l'une pour l'autre. La tour pèse 3,1 Gio et encoder une image
coûte des secondes sur le CPU, alors qu'un client renvoie tout l'historique, images comprises, à chaque tour.

## Décision

Avant de lire un prompt, le moteur remplace chaque `[IMG]` par un id à lui, au-delà du vocabulaire, qui désigne une place
d'une image. Une galerie associe à ces ids les vecteurs de la tour ; elle reconnaît une image à ses pixels préparés, ceux que la
tour lit, et lui rend alors les mêmes ids. Un id n'est jamais réutilisé. La galerie garde les images du prompt en cours et
quelques-unes des plus récentes. La tour n'est construite, et ses poids lus, qu'au premier prompt qui montre une image.

## Alternatives écartées

- **Garder à côté des ids une empreinte des images** : la reprise, les points de reprise, les préfixes gardés et le drafter
  devraient chacun la comparer ; un oubli confondrait deux images sans bruit.
- **Oublier la conversation dès qu'un prompt porte une image** : sûr, mais le préfixe système et l'historique seraient relus à
  chaque tour.
- **Reconnaître une image au fichier reçu** : le même fichier compressé autrement serait réencodé ; comparer les pixels
  préparés est exact et coûte quelques dizaines de millisecondes.

## Conséquences

La logique de reprise ne change pas. Chaque lecture d'un id passe par `embeddingOf`, qui refuse un id inconnu. La galerie
occupe au plus quelques centaines de Mio. Un moteur qui n'a pas de tour vision refuse les images plutôt que de lire des `[IMG]`
sans elles.
