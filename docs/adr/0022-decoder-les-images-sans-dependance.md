# 0022. Décoder les images par du code du projet, au pixel près de PIL

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #11, #62

## Contexte

L'encodeur vision de Mistral 5 reçoit des pixels : il faut lire les fichiers qu'un client envoie, PNG et JPEG pour
l'essentiel. La référence, `mistral-common`, les lit avec PIL (libpng, libjpeg). LocalMind n'a presque aucune dépendance, et
c'est voulu.

## Décision

`lm.image` décode lui-même PNG (tous les types de couleur et profondeurs, entrelacés ou non) et JPEG (8 bits, Huffman,
séquentiel et progressif, en gris, YCbCr ou RVB). La transformée inverse, le suréchantillonnage et la conversion de couleur
sont ceux de libjpeg par défaut, et la conversion en RVB suit celle de PIL puis de `mistral-common`, mode par mode : les pixels
sont les mêmes, au bit près, ce que `tests/data/image` vérifie (`tools/gen_image_reference.py`).

Ces fichiers viennent de clients : chaque lecture est bornée, la taille décompressée est connue d'après l'en-tête et jamais
dépassée, et une image de plus de 89 478 485 pixels (le seuil d'avertissement de PIL) est refusée.

## Alternatives écartées

- **libpng et libjpeg** : deux dépendances à trouver sur chaque système, surtout sous Windows.
- **stb_image**, un en-tête du domaine public : petit, mais c'est une dépendance de plus, et ses pixels JPEG diffèrent de ceux
  de libjpeg : la comparaison avec la référence ne pourrait plus être exacte.
- **Décoder dans l'interface** (le navigateur) : les clients de l'API envoient des fichiers, pas des pixels.

## Conséquences

Environ 800 lignes à maintenir. Les formats sans décodeur ici (WebP, GIF, BMP, TIFF, CMJN, 12 bits, arithmétique) sont refusés ;
l'interface peut les convertir en PNG avant l'envoi. L'orientation EXIF n'est pas appliquée, comme dans la référence.
