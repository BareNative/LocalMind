# 0015. Lancer les experts routés d'un bloc avant son mélangeur

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #5

## Contexte

Le routeur d'un bloc lit son entrée avant le mélangeur (MoE « shortcut »). Les experts étaient pourtant calculés après lui,
alors qu'ils représentaient environ 30 % du temps d'un token avec un cache GPU rempli.

## Décision

Token par token, au début d'un bloc : routeur et projection latente, soumission au GPU des experts qu'il détient, et calcul des
autres par le processeur sur un second fil du moteur (avec la demande de lecture à l'arène quand elle est ouverte). Le mélangeur
tourne pendant ce temps. Les sorties sont collectées après lui. Les experts ont leurs propres tampons Vulkan, puisque des
produits s'exécutent entre leur soumission et la collecte.

L'admission d'un expert manqué dans le cache du GPU reste après la collecte. Le transférer pendant le mélangeur le ferait
calculer par le GPU au lieu du processeur, et demanderait une file de transfert séparée : ce n'est pas fait.

Le résultat est le même au bit près avec et sans (`--no-prefetch` garde l'ordre de référence). La lecture du prompt par paquets
n'est pas concernée.

## Alternatives écartées

- Lancer les experts après le mélangeur mais recouvrir les couches entre elles : le routeur d'un bloc a besoin de la sortie du
  précédent.
- Soumettre aussi depuis le second fil : la file et les tampons Vulkan ne se partagent pas entre fils sans verrou, et la
  soumission au GPU est déjà asynchrone.

## Conséquences

Le second fil et le mélangeur partagent le même groupe de fils de calcul, une région parallèle à la fois : sans GPU, les deux se
disputent le processeur et il n'y a rien à gagner.

## Mesures

Ryzen 9 3900X, Radeon AI PRO R9700, Mistral 5 Nano, `--run`, température 0, même prompt court, trois répétitions (deux au moins
pour l'arène). « Experts routés » est le temps que le fil principal leur consacre par token, attente comprise.

| Cas | tokens/s avant | tokens/s après | experts routés avant | après |
| --- | --- | --- | --- | --- |
| Cache rempli d'après le profil, 300 tokens | 12,4 à 12,5 | 13,4 à 13,5 | 23,6 à 23,9 ms (30 %) | 11,8 à 12,0 ms (16 %) |
| Sans profil, 300 tokens | 10,2 à 10,3 | 11,6 à 11,7 | 39,5 à 40,0 ms (39 %) | 24,6 à 24,9 ms (27 %) |
| Arène de 8 Gio, 200 tokens | 9,9 à 10,8 | 10,1 à 11,3 | 31 à 46 ms (34 à 43 %) | 18 à 27 ms (21 à 28 %) |
| Processeur seul, 30 tokens | 5,5 à 5,7 | 5,4 à 5,6 | 37 à 39 ms (29 %) | 37 à 38 ms (29 %) |
