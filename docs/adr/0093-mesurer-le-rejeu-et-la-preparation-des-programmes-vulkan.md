# 0093. Préparer le programme Vulkan suivant pendant que la carte calcule, sans rejouer les commandes

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #199 ; complète les ADR 0055 et 0092

## Contexte

L'ADR 0092 a écarté le rejeu des commandes et deux programmes en vol sur des plafonds calculés : moins de 5 % chacun. Un calcul n'est pas une
mesure. Un prototype jetable met donc dans un seul exécutable, au choix :

- **le rejeu par programme** : ses commandes sont gardées et resservent quand les mêmes étapes reviennent aux mêmes endroits ; seules les données
  envoyées sont recopiées ;
- **le rejeu par partie** : la même chose, l'attention creuse à part, puisque ses constantes suivent la position du jeton ;
- **la préparation à l'avance** : le programme qui reprend le jeton est enregistré, dans un second tampon de commandes, pendant que la carte
  calcule ses experts et l'hôte les absents ; il est envoyé dès que ceux-ci sont prêts ;
- **l'envoi à l'avance** : ce programme préparé est aussi soumis avant que ses données existent, derrière un sémaphore de timeline que l'hôte signale.
  Il faut une seconde file, sinon les copies vers le cache d'experts attendraient derrière lui.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700 (RADV), température 0, profil d'experts figé. Deux courses entières diffèrent de plus de 10 % d'une fois
à l'autre, plus que ce qui est cherché. La variante est donc mise en marche un jeton sur deux, puis sur les autres jetons dans une seconde course de
même texte : chaque jeton est comparé à lui-même. Rapport médian des vitesses et intervalle à 95 % par rééchantillonnage :

| Variante | `--vram` | Jetons | Sans, ms | Avec, ms | Vitesse, médiane | Intervalle |
|---|---:|---:|---:|---:|---:|---|
| Rejeu par programme | 26 | 195 | 32,8 | 34,6 | × 0,953 | 0,939 à 0,963 |
| Rejeu par partie | 26 | 195 | 32,4 | 34,4 | × 0,935 | 0,926 à 0,948 |
| Rejeu par programme, après 420 jetons | 26 | 47 | 34,1 | 35,1 | × 0,959 | 0,956 à 0,969 |
| Rejeu par partie, après 420 jetons | 26 | 47 | 33,9 | 36,0 | × 0,943 | 0,927 à 0,971 |
| Préparation à l'avance | 20 | 195 | 41,3 | 40,3 | × 1,019 | 1,014 à 1,032 |
| Préparation à l'avance | 26 | 195 | 34,0 | 32,7 | × 1,032 | 1,021 à 1,048 |
| Préparation à l'avance, reprise | 26 | 195 | 36,7 | 35,6 | × 1,030 | 1,024 à 1,040 |
| Préparation à l'avance | 29 | 195 | 35,7 | 34,5 | × 1,038 | 1,025 à 1,047 |
| Liste des étapes composée à l'avance, sans l'enregistrer | 26 | 195 | 31,8 | 31,9 | × 0,995 | 0,991 à 1,007 |
| Préparation à l'avance, files de calcul seul | 26 | 195 | 45,8 | 44,5 | × 1,023 | 1,017 à 1,028 |
| Envoi à l'avance, files de calcul seul | 26 | 195 | 45,8 | 44,7 | × 1,023 | 1,016 à 1,032 |

À chaque budget de mémoire, toutes les variantes donnent le même texte. Avec le rejeu, la préparation ou la variante de base dans toute la course, les
experts absents et le nombre de programmes sont les mêmes aussi, et la suite de tests passe.

- **Le rejeu perd.** Sur 150 jetons, un programme sur trois seulement (1 603 sur 4 592) retrouve ses commandes, et une partie sur deux (4 472 sur
  9 657). Reconnaître un programme et garder ceux qui ne resserviront pas coûte plus que les enregistrements épargnés : 145 à 160 µs par programme
  au lieu de 76 à 90.
- **La préparation gagne de 1,0 à 1,3 ms par jeton dans le prototype.** L'envoi d'un programme préparé ne prend plus que 22 à 26 µs. Le gain vient de l'enregistrement,
  puisque composer la liste seule ne rapporte rien.
- **Soumettre avant d'avoir les données n'ajoute rien** à la préparation. Et les files de calcul seul, qu'il impose sur cette carte, coûtent à elles
  seules une dizaine de millisecondes par jeton.

La préparation, une fois écrite dans le moteur, a été mesurée de la même façon, sur 195 jetons :

| `--vram` | Sans, ms | Avec, ms | Vitesse, médiane | Intervalle |
|---:|---:|---:|---:|---|
| 20 | 43,0 | 41,9 | × 1,026 | 1,013 à 1,035 |
| 26 | 37,7 | 36,0 | × 1,047 | 1,027 à 1,063 |
| 29 | 33,8 | 32,0 | × 1,047 | 1,030 à 1,066 |

## Décision

**Quand un programme s'arrête sur un expert absent, le moteur prépare le suivant pendant que la carte calcule le reste du bloc et l'hôte l'expert.**

- L'interface des appareils a deux opérations de plus : `prepare()` prend le programme, `submitPrepared()` l'envoie. L'appareil le garde lui-même : rien ne
  dépend de l'adresse d'un objet de l'appelant.
- Sous Vulkan, un second jeu de tampons (commandes, barrière, horodatages, transferts) reçoit l'enregistrement. Un seul programme est en vol à la fois.
- Les données envoyées ne sont lues qu'à l'envoi : la sortie des experts de l'hôte, et la place de chaque expert dans le cache, qui a pu changer entre-temps.
- HIP, Metal et CUDA lancent leurs noyaux un par un : ils gardent le programme et font tout à l'envoi.

**Nous n'adoptons ni le rejeu, ni l'envoi derrière un sémaphore de timeline** : le premier ralentit, le second ne rapporte rien de plus. Le prototype
n'est pas versé dans le dépôt.

## Alternatives écartées

- **Laisser la préparation hors du moteur**, pour garder l'interface plus petite. Le gain mesuré dépasse son intervalle d'erreur aux trois budgets de mémoire, et le
  texte ne change pas.
- **Reconnaître le programme préparé à son adresse**, comme le prototype. Un autre programme peut naître à la même adresse et partir avec les commandes du premier.
- **Comparer des courses entières.** Leur dispersion cache l'effet : pour la même variante de base, de 24,6 à 29,5 jetons/s.

## Conséquences

Le gain ne vaut que pour les jetons dont un expert manque à la carte, avec le préchargement : `--no-prefetch` et un cache qui tient tous les experts n'en
tirent rien. Ces mesures portent sur une carte, un pilote et un modèle, en génération un jeton à la fois ; elles ne disent rien de la lecture des
prompts. Le rejeu est à revoir si l'enregistrement coûte nettement plus cher ailleurs, ou si les programmes cessent de dépendre de la position.
