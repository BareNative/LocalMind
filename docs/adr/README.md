# Décisions d'architecture

Ce dossier garde les décisions d'architecture de LocalMind (*Architecture Decision Records*, ADR). Une ADR dit **pourquoi**
le code est fait ainsi, ce que le code ne dit pas : le contexte, le choix retenu, ce qu'il coûte. Elles sont écrites **en
français**, comme le reste de la documentation.

## Quand en écrire une

Une décision mérite une ADR quand un lecteur du code se demanderait « pourquoi pas autrement ? » : un choix d'outil, de format,
de structure des modules, de compromis entre vitesse et exactitude, ou une règle de méthode. Un correctif ou une fonctionnalité
qui suit les choix existants n'en demande pas.

## Comment

1. Copier [0000-modele.md](0000-modele.md) en `NNNN-titre-court.md`, `NNNN` étant le numéro suivant de la liste.
2. La proposer dans la pull request qui met la décision en œuvre (ou juste avant), avec le statut `proposée`.
3. Une ADR acceptée ne se réécrit pas : une décision qui change donne une **nouvelle** ADR, qui `remplace` l'ancienne, dont le
   statut devient `remplacée par NNNN`.

## Liste

| N° | Titre | Statut |
| --- | --- | --- |
| [0001](0001-enregistrer-les-decisions.md) | Enregistrer les décisions d'architecture | acceptée |
| [0002](0002-modules-cpp23-et-facade.md) | Modules C++23 et façade pour le code à en-têtes | acceptée |
| [0003](0003-placement-mesure-sur-trois-niveaux.md) | Placer les poids sur trois niveaux d'après des mesures | acceptée |
| [0004](0004-chemin-de-reference-et-egalite-binaire.md) | Garder un chemin de référence et comparer bit à bit | acceptée |
| [0005](0005-licence.md) | Licence : Apache 2.0 ou CeCILL-B, au choix | remplacée par 0038 |
| [0006](0006-tests-bdd-de-webfront.md) | Tests écrits avec le framework BDD de WebFront | acceptée |
| [0007](0007-en-tete-des-fichiers-sources.md) | En-tête des fichiers sources | acceptée |
| [0008](0008-historique-des-requetes-en-memoire.md) | Historique des requêtes en mémoire, exporté à la demande | acceptée |
| [0009](0009-annuler-les-tokens-refuses-par-copie-des-memoires.md) | Annuler les tokens refusés en restaurant une copie des mémoires récurrentes | acceptée |
| [0010](0010-charger-le-drafter-la-ou-il-accelere.md) | Charger le drafter seulement là où la mesure montre un gain | acceptée |
| [0011](0011-readme-en-anglais-et-traductions.md) | README en anglais britannique, traduit dans docs | acceptée |
| [0012](0012-outils-integres-en-lecture-seule.md) | Exécuter quelques outils intégrés, en lecture seule, après approbation | acceptée |
| [0013](0013-lectures-directes-des-experts.md) | Lire par E/S directes les experts qui ne tiennent pas en RAM | proposée |
| [0014](0014-profil-d-usage-des-experts.md) | Garder un profil d'usage des experts d'une session à l'autre | proposée |
| [0015](0015-experts-lances-avant-le-melangeur.md) | Lancer les experts routés d'un bloc avant son mélangeur | proposée |
| [0016](0016-experts-entiers-w4a8.md) | Calculer au choix les experts routés en entiers (W4A8) | proposée |
| [0017](0017-tronc-fp8-sur-un-octet.md) | Garder les matrices FP8 du tronc sur un octet par poids | proposée |
| [0018](0018-programmes-gpu.md) | Enchaîner sur le GPU les étapes d'une sous-couche dans des programmes | proposée |
| [0019](0019-lire-les-gguf-des-modeles-denses.md) | Lire les fichiers GGUF des modèles denses, pour trois formats | acceptée |
| [0020](0020-activation-gpu-par-table.md) | Lire sur le GPU l'activation dans une table calculée par le CPU | proposée |
| [0021](0021-utf8-sous-windows.md) | UTF-8 sous Windows par le manifeste de l'application | proposée |
| [0022](0022-decoder-les-images-sans-dependance.md) | Décoder les images par du code du projet, au pixel près de PIL | proposée |
| [0023](0023-images-dans-letat-du-moteur.md) | Nommer chaque place d'une image par un id au-delà du vocabulaire | proposée |
| [0024](0024-mesurer-le-calcul-des-experts.md) | Mesurer le débit auquel le processeur calcule les experts | proposée |
| [0025](0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md) | MTP quand la carte ne garde qu'une partie des experts : une proposition, couche par couche | proposée |
| [0026](0026-encodeur-vision-sur-le-gpu.md) | Calculer l'encodeur vision sur le GPU sans y garder ses poids | proposée |
| [0027](0027-arene-des-experts-en-memoire-unifiee.md) | En mémoire unifiée, garder une arène aux experts, puis donner au GPU ce qui tient | proposée |
| [0028](0028-reglages-declares-et-choix-automatique.md) | Déclarer les réglages à un seul endroit et borner ce que le choix automatique peut changer | proposée |
| [0029](0029-mesurer-les-configurations.md) | Mesurer les configurations en génération gloutonne, depuis le même état des caches | proposée |
| [0030](0030-produits-gguf-en-flottants.md) | Calculer les produits des poids GGUF en flottants, avec l'activation intacte | proposée |
| [0031](0031-gguf-tokenizer-et-configuration-du-modele-d-origine.md) | Prendre le tokenizer et la configuration d'un GGUF dans le dépôt du modèle d'origine | proposée |
| [0032](0032-choisir-un-reglage-a-la-fois.md) | Choisir les réglages un à la fois, et seulement quand l'écart dépasse la dispersion | proposée |
| [0033](0033-reglages-choisis-a-la-main.md) | Garder par modèle les réglages choisis à la main, et les appliquer à chaud quand c'est possible | proposée |
| [0034](0034-comparer-les-mesures-dans-l-interface.md) | Comparer les mesures dans l'interface : graphiques en HTML, chacun avec son tableau | proposée |
| [0035](0035-generation-gloutonne-et-etat-du-cache-d-experts.md) | La génération gloutonne sur GPU dépend de l'état du cache d'experts | proposée |
| [0036](0036-mtp-sur-gpu-mesures-et-seuil.md) | MTP sur GPU : ce que coûte une passe, et le seuil à franchir | proposée |
| [0037](0037-plan-execution.md) | Séparer le programme du modèle de son plan d’exécution | proposée |
| [0038](0038-double-licence-eupl-ou-commerciale.md) | Double licence : EUPL 1.2 ou commerciale | acceptée |
| [0039](0039-spans-et-deux-horloges.md) | Tracer les attentes du moteur, sans mêler l'horloge de la carte à celle de l'hôte | proposée |
| [0040](0040-enregistrer-les-routes-et-rejouer-les-decisions.md) | Enregistrer les routes, et rejouer les décisions de cache avec le code du moteur | proposée |
| [0042](0042-dispositions-verifiees.md) | Décrire et vérifier les vues de poids à un seul endroit, sans changer les octets du checkpoint | proposée |
| [0044](0044-identite-des-accelerateurs.md) | Identifier les accélérateurs sans réunir ce qui est incertain | proposée |
| [0045](0045-budget-inconnu-et-reservation.md) | Garder un budget inconnu comme tel, et le vérifier par une réservation bornée | proposée |
| [0046](0046-candidats-du-planificateur.md) | Évaluer chaque accélérateur avant d'en choisir un | proposée |
| [0047](0047-liens-orientes.md) | Mesurer des liens orientés, par taille et sous charge | proposée |
| [0048](0048-voie-de-lecture-separee-de-l-arene.md) | Séparer la voie de lecture de l'arène des experts | proposée |
| [0049](0049-io-uring-mesure-et-ecarte.md) | Garder le pool de fils : `io_uring` mesuré et non adopté | proposée |
| [0050](0050-lectures-a-la-demande.md) | Lire les experts à la demande, sans regroupement, tri ni anticipation | proposée |
| [0051](0051-ne-pas-importer-l-arene-dans-vulkan.md) | Ne pas importer l'arène des experts dans Vulkan | proposée |
| [0052](0052-decrire-les-segments-par-les-plages-lues-et-ecrites.md) | Décrire un segment par les plages que ses nœuds lisent et écrivent | proposée |
| [0053](0053-tickets-par-file-et-proprietes-retenues.md) | Suivre le travail asynchrone par des tickets par file, et retenir ce qu'il touche jusqu'à sa fin | proposée |
| [0054](0054-publier-l-etat-quand-chaque-proprietaire-a-fini.md) | Publier l'état d'une session quand chaque propriétaire a fini, et garder les emplacements lus | proposée |
| [0055](0055-attendre-la-copie-des-experts-vers-le-cache.md) | Attendre la copie des experts vers le cache, faute de gain mesuré à la recouvrir | proposée |
| [0056](0056-garder-les-allocations-et-le-niveau-c23-du-chemin-processeur.md) | Garder les allocations par lot d'experts et le niveau C++23 sur le chemin processeur | proposée |
| [0057](0057-produit-mxfp4-neon-dans-l-ordre-d-avx2.md) | Calculer le produit MXFP4 en NEON dans l'ordre d'addition d'AVX2 | proposée |
| [0058](0058-garder-les-tampons-par-lot-et-le-pool-exclusif.md) | Garder les tampons par lot d'experts et un pool de threads exclusif | proposée |
| [0059](0059-rien-adopter-du-simd-portable-des-accesseurs-et-des-senders.md) | N'adopter ni le SIMD portable, ni les accesseurs de C++26, ni les senders | proposée |
| [0060](0060-ouvrir-le-runtime-hip-a-l-execution.md) | Ouvrir le runtime HIP à l'exécution, et compiler ses noyaux sur la machine | proposée |
| [0061](0061-garder-les-lectures-directes-sous-macos.md) | Garder sous macOS les lectures directes, sans entretien du SSD | proposée |
| [0062](0062-ne-pas-verrouiller-l-arene-des-experts.md) | Ne pas verrouiller l'arène des experts pour l'instant | proposée |
| [0063](0063-garder-les-lectures-directes-sous-windows.md) | Garder sous Windows le pool de lectures directes, sans entretien du SSD | proposée |
| [0064](0064-garder-l-arene-paginable-sous-windows.md) | Garder l'arène paginable sous Windows, le refus de verrouiller étant sans coût | proposée |
| [0065](0065-repli-du-job-macos-sur-un-runner-local.md) | Donner le job macOS à un Mac local quand GitHub n'a pas de runner | proposée |
| [0066](0066-tenir-le-mac-eveille-tant-que-des-jobs-sont-a-servir.md) | Tenir le Mac éveillé tant que des jobs macOS sont à servir | proposée |
| [0067](0067-activation-du-processeur-par-table.md) | Lire aussi sur le processeur l'activation dans une table | proposée |
| [0068](0068-decoder-une-fois-les-lignes-du-tronc.md) | Décoder une fois les lignes du tronc pour plusieurs vecteurs, sans fusion hors d'AVX2 | proposée |
| [0069](0069-poids-w4a8-non-signes-sur-x86.md) | Donner aux produits W4A8 de x86 des poids non signés | proposée |
| [0070](0070-hip-reste-au-choix-de-l-utilisateur.md) | HIP reste au choix de l'utilisateur, et Vulkan le défaut sur les cartes AMD | proposée |
| [0071](0071-attention-creuse-par-tuiles.md) | Calculer l'attention creuse du processeur par tuiles du cache, toutes les têtes ensemble | proposée |
| [0072](0072-metal-par-le-peripherique-a-flux.md) | Parler à Metal depuis C++, par le périphérique à flux écrit pour HIP | proposée |
| [0073](0073-prompts-metal-par-tuiles.md) | Lire les prompts sur Metal par nos tuiles, sans MLX ni opérations tensorielles | proposée |
| [0074](0074-experts-en-memoire-partagee.md) | Écrire les experts là où le GPU Apple les lit | proposée |
| [0075](0075-une-ligne-par-groupe-sur-les-cartes-amd-dediees.md) | Une ligne par groupe de travail sur les cartes AMD dédiées, 64 ailleurs | proposée |
| [0076](0076-prompts-vulkan-par-tuiles-a-ordre-garde.md) | Lire les morceaux de prompt sur Vulkan par des tuiles qui gardent l'ordre des sommes | proposée |
| [0077](0077-embarquer-les-noyaux-cuda-compiles.md) | Ouvrir le pilote CUDA à l'exécution, et embarquer ses noyaux déjà compilés | proposée |
| [0078](0078-rejouer-les-lancements-par-graphes-cuda.md) | Rejouer les lancements CUDA par graphes, reconnus à leur forme | proposée |
| [0079](0079-cuda-reste-au-choix-de-l-utilisateur.md) | CUDA reste au choix de l'utilisateur, tant que le protocole ne l'a pas départagé de Vulkan | remplacée par [0206](0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md) |
| [0080](0080-router-avant-le-melangeur-dans-le-programme-de-jeton.md) | Router avant le mélangeur dans le programme de jeton entier | proposée |
| [0081](0081-lire-les-poids-vulkan-par-blocs-de-16-octets.md) | Lire les poids des produits Vulkan par blocs de 16 octets | proposée |
| [0082](0082-arrondir-dans-le-produit.md) | Arrondir en BF16 dans le produit | proposée |
| [0083](0083-reglages-libres-et-arithmetique-des-shaders.md) | Séparer les réglages libres d'un shader de son arithmétique | proposée |
| [0084](0084-lire-avant-d-additionner.md) | Dans un shader, lire les valeurs avant de les additionner | proposée |
| [0085](0085-mtp-sur-gpu-remesuree.md) | MTP sur GPU, remesurée : rien à reprendre du fork | proposée |
| [0086](0086-regarder-ce-que-le-modele-calcule.md) | Regarder ce que le modèle calcule, sans y toucher | proposée |
| [0087](0087-lire-ministral-3-en-fp8.md) | Lire Ministral 3 dans ses poids FP8, avec les noyaux FP8 existants | proposée |
| [0088](0088-decrire-une-sous-couche-une-fois.md) | Décrire une sous-couche une fois, et la parcourir de deux façons | proposée |
| [0089](0089-mesurer-les-liens-pendant-que-la-carte-calcule.md) | Mesurer les liens d'une carte pendant qu'elle calcule | proposée |
| [0090](0090-essayer-hip-et-cuda-dans-la-recherche-automatique.md) | Essayer HIP, CUDA et Metal dans la recherche automatique des réglages | proposée |
| [0091](0091-envoyer-les-experts-d-un-morceau-en-une-fois.md) | Envoyer en une fois les experts d'un morceau de prompt | proposée |
| [0092](0092-reprendre-un-jeton-avec-la-projection-des-experts.md) | Reprendre un jeton avec la projection de ses experts, et ne pas rejouer les programmes Vulkan | proposée |
| [0093](0093-mesurer-le-rejeu-et-la-preparation-des-programmes-vulkan.md) | Préparer le programme Vulkan suivant pendant que la carte calcule, sans rejouer les commandes | proposée |
| [0094](0094-un-panneau-pour-ce-que-le-modele-calcule.md) | Montrer ce que le modèle calcule dans un panneau détachable, qui interroge les services | proposée |
| [0095](0095-garder-les-etats-caches-le-temps-d-une-vue.md) | Garder les états cachés le temps d'une vue, et les lire avec la tête du modèle | proposée |
| [0096](0096-mistral-small-4-dans-le-moteur-dense.md) | Lire Mistral Small 4 dans le moteur dense, et garder en cache ses vecteurs latents | proposée |
| [0097](0097-suivre-apply-scale-pour-l-attention-latente.md) | Suivre `apply_scale` pour les scores de l'attention latente | proposée |
| [0098](0098-calculer-par-direct3d-12-avec-le-peripherique-a-flux.md) | Calculer par Direct3D 12 avec le périphérique à flux, et compiler ses noyaux à la construction | proposée |
| [0099](0099-lire-les-prompts-par-matrices-cooperatives.md) | Lire les prompts par les matrices coopératives BF16 et FP8 du pilote | proposée |
| [0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md) | Prendre l'arène des experts dans la mémoire du pilote, quand une arène est demandée | proposée |
| [0101](0101-calculer-les-experts-absents-sur-la-carte.md) | Calculer sur la carte les experts qu'elle n'a pas, en les lisant dans l'arène | proposée |
| [0102](0102-lire-les-prompts-par-grands-morceaux.md) | Lire les prompts par grands morceaux, chaque expert calculé une fois pour les jetons qui le demandent | proposée |
| [0103](0103-des-marges-de-qualite-avant-les-mesures-de-vitesse.md) | Juger ce qu'un chemin plus rapide calcule avant de comparer sa vitesse | proposée |
| [0104](0104-lire-les-poids-une-fois-pour-plusieurs-vecteurs-sur-hip.md) | Lire les poids une fois pour plusieurs vecteurs sur HIP, sans les entrelacer | proposée |
| [0105](0105-calculer-les-experts-de-l-hote-par-groupes-sur-hip.md) | Calculer les experts de l'hôte par groupes sur HIP, pendant que d'autres sont copiés | proposée |
| [0106](0106-aussi-bon-que-strata.md) | Demander à un chemin plus rapide d'être aussi juste que Strata | proposée |
| [0107](0107-prendre-ensemble-les-jetons-d-un-prompt-dans-les-programmes.md) | Prendre ensemble les jetons d'un prompt dans les programmes du GPU | proposée |
| [0108](0108-etaler-la-recurrence-gdp-sur-les-sous-groupes.md) | Étaler la récurrence GDP sur les sous-groupes du GPU | proposée |
| [0109](0109-lire-les-prompts-par-blocs-de-2048-jetons.md) | Lire les prompts par blocs de 2 048 jetons, et le tronc par morceaux de 256 | proposée |
| [0110](0110-juger-les-jetons-proposes-dans-un-seul-programme.md) | Juger les jetons proposés dans un seul programme, qui lit les poids une fois | proposée |
| [0111](0111-ne-proposer-que-ce-qui-sera-sans-doute-accepte.md) | Proposer sur la carte, et seulement ce qui sera sans doute accepté | proposée |
| [0112](0112-enregistrer-le-jeton-suivant-et-calculer-les-experts-a-cote-du-mixeur.md) | Enregistrer le programme du jeton suivant pendant le calcul, et calculer les experts à côté du mixeur | proposée |
| [0113](0113-garder-sur-la-carte-les-experts-qu-elle-vient-de-lire.md) | Garder sur la carte les experts qu'elle vient de lire | proposée |
| [0114](0114-demander-l-arene-des-experts-quand-la-memoire-le-permet.md) | Demander l'arène des experts quand la mémoire le permet | proposée |
| [0115](0115-partager-dans-un-groupe-ce-qui-n-est-pas-une-somme.md) | Partager dans un groupe d'invocations tout ce qui n'est pas une somme dans l'ordre | proposée |
| [0116](0116-calculer-cote-a-cote-les-experts-des-jetons-d-une-passe.md) | Calculer côte à côte les experts des jetons d'une passe | proposée |
| [0117](0117-garder-les-entrees-des-experts-pour-plusieurs-lignes.md) | Garder dans les registres les entrées des experts pour plusieurs lignes | proposée |
| [0118](0118-enregistrer-d-avance-les-passes-du-drafter.md) | Enregistrer d'avance les passes qui peuvent suivre celle du drafter | proposée |
| [0119](0119-faire-les-comptes-pendant-que-la-carte-calcule.md) | Faire les comptes d'une passe pendant que la carte calcule la tête | proposée |
| [0120](0120-arrondir-sur-un-octet-les-matrices-bf16-de-la-carte.md) | Proposer d'arrondir sur un octet les matrices BF16 de la carte | proposée |
| [0121](0121-charger-une-fois-par-tete-ce-que-ses-valeurs-partagent.md) | Charger une fois par tête ce que ses valeurs pondérées partagent | proposée |
| [0122](0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md) | Charger le drafter à côté d'une carte qui lit tous les experts | proposée |
| [0123](0123-garder-sur-la-carte-les-flux-d-un-prompt.md) | Garder sur la carte les flux résiduels d'un prompt | proposée |
| [0124](0124-enregistrer-la-suite-d-un-bloc-pendant-le-calcul-de-ses-experts.md) | Enregistrer la suite d'un bloc pendant le calcul de ses experts | proposée |
| [0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md) | Copier d'avance les experts probables du bloc suivant, sur d'autres files de la carte | proposée |
| [0126](0126-calculer-les-experts-du-cache-pendant-que-les-autres-arrivent.md) | Calculer les experts du cache pendant que les derniers arrivent | proposée |
| [0127](0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md) | Prendre jusqu'à 128 jetons par groupe dans les produits d'un prompt | proposée |
| [0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md) | Calculer les experts d'un prompt par les matrices coopératives | proposée |
| [0129](0129-donner-aux-tests-le-seuil-des-tuiles.md) | Donner aux tests le seuil des tuiles, et lancer les scénarios côte à côte | proposée |
| [0130](0130-ajouter-trente-questions-au-travail-fige.md) | Ajouter trente questions au travail figé | proposée |
| [0131](0131-ecrire-le-cache-du-drafter-a-la-fin-du-prompt-sur-la-carte.md) | Écrire le cache du drafter à la fin du prompt, sur la carte | proposée |
| [0132](0132-laisser-sur-la-carte-les-entrees-des-experts-d-un-prompt.md) | Laisser sur la carte les entrées des experts d'un prompt | proposée |
| [0133](0133-lire-avec-le-dernier-bloc-les-jetons-qui-resteraient.md) | Lire avec le dernier bloc d'un prompt les quelques jetons qui resteraient | proposée |
| [0134](0134-copier-les-experts-par-les-moteurs-de-copie.md) | Copier les experts attendus par les moteurs de copie, quand le pilote les montre | proposée |
| [0135](0135-preter-au-cache-la-place-des-copies-entre-deux-prompts.md) | Prêter au cache, entre deux prompts, la place réservée aux copies | proposée |
| [0136](0136-decoder-une-fois-chaque-cle-pour-quatre-tetes.md) | Décoder une fois chaque clé pour quatre têtes de l'attention creuse | proposée |
| [0137](0137-enregistrer-la-suite-d-un-bloc-pendant-le-precedent.md) | Enregistrer la suite d'un bloc pendant que la carte calcule le précédent | proposée |
| [0138](0138-une-plage-pour-des-etapes-regulieres.md) | Une seule plage pour des étapes côte à côte et régulières | proposée |
| [0139](0139-ne-reserver-que-peu-de-memoire-partagee.md) | Ne réserver que peu de mémoire partagée dans les produits du prompt | proposée |
| [0140](0140-decoder-les-poids-d-un-expert-deux-par-deux.md) | Décoder les poids d'un expert deux par deux | remplacée par 0164 |
| [0141](0141-de-grandes-reserves-d-experts.md) | De grandes réserves d'experts | proposée |
| [0142](0142-garder-les-commandes-d-une-passe-a-l-autre.md) | Garder les commandes d'une passe à l'autre | proposée |
| [0143](0143-attendre-moins-dans-l-attention-et-le-routeur.md) | Attendre moins dans l'attention et le routeur | proposée |
| [0144](0144-tirer-plus-de-candidats-au-remplacement.md) | Tirer plus de candidats au remplacement d'un expert | proposée |
| [0145](0145-proposer-la-suite-d-un-passage-deja-lu.md) | Proposer la suite d'un passage déjà lu | proposée |
| [0146](0146-charger-une-fois-les-entrees-de-quelques-jetons.md) | Charger une fois les entrées de quelques jetons | proposée |
| [0147](0147-reprendre-sept-jetons-apres-un-long-passage.md) | Reprendre sept jetons après un long passage | proposée |
| [0148](0148-juger-une-proposition-a-une-chance-sur-deux.md) | Juger une proposition à partir d'une chance sur deux | proposée |
| [0149](0149-garder-les-conversations-quittees.md) | Garder les conversations quittées | proposée |
| [0150](0150-laisser-de-la-memoire-partagee-aux-autres-programmes.md) | Laisser de la mémoire partagée aux autres programmes | proposée |
| [0151](0151-couvrir-les-experts-avec-l-arene-et-la-carte.md) | Couvrir les experts avec l'arène et la carte | proposée |
| [0152](0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md) | Arrondir par défaut les matrices BF16 de la carte | proposée |
| [0153](0153-laisser-l-arene-manquer-plus-d-experts.md) | Laisser l'arène manquer plus d'experts que la carte tient | proposée |
| [0154](0154-ne-pas-attendre-les-experts-recrits.md) | Ne pas attendre les experts que la carte récrit | proposée |
| [0155](0155-lire-les-longs-prompts-par-blocs-de-4096-jetons.md) | Lire les longs prompts par blocs de 4 096 jetons | proposée |
| [0156](0156-precharger-aussi-les-experts-sans-historique.md) | Précharger aussi les experts dont l'historique ne dit rien | proposée |
| [0157](0157-garder-dans-l-arene-les-doubles-des-experts-de-passage.md) | Garder dans l'arène les doubles des experts de passage | proposée |
| [0158](0158-ecrire-les-lignes-du-drafter-avec-la-proposition-suivante.md) | Écrire les lignes du drafter avec la proposition suivante | proposée |
| [0159](0159-lire-les-premiers-resultats-d-un-programme-avant-sa-fin.md) | Lire les premiers résultats d'un programme avant sa fin | proposée |
| [0160](0160-calculer-les-scores-dans-le-programme-de-la-passe.md) | Calculer les scores dans le programme de la passe | proposée |
| [0161](0161-envoyer-une-fois-les-plongements-d-un-prompt.md) | Envoyer une seule fois les plongements d'un prompt | proposée |
| [0162](0162-croiser-plusieurs-lignes-de-tuiles-dans-les-produits-d-un-prompt.md) | Croiser plusieurs lignes de tuiles dans les produits d'un prompt | proposée |
| [0163](0163-lire-les-poids-et-les-entrees-par-lignes-de-cache-entieres.md) | Lire les poids et les entrées par lignes de cache entières | proposée |
| [0164](0164-decoder-les-experts-d-un-prompt-par-quatre.md) | Décoder les experts d'un prompt par quatre et lire plusieurs tours d'avance | proposée |
| [0165](0165-lire-d-avance-ce-qu-un-jeton-apporte-a-la-recurrence.md) | Lire d'avance tout ce qu'un jeton apporte à la récurrence GDP | proposée |
| [0166](0166-calculer-l-attention-eparse-par-quatre-tetes.md) | Calculer l'attention éparse par quatre têtes | proposée |
| [0167](0167-lancer-ensemble-les-pas-des-jetons-d-un-prompt.md) | Lancer ensemble les pas des jetons d'un prompt | proposée |
| [0168](0168-copier-les-experts-choisis-des-que-le-routeur-a-repondu.md) | Copier les experts choisis dès que le routeur a répondu | proposée |
| [0169](0169-remplir-les-caches-pendant-les-premieres-requetes.md) | Remplir les caches pendant les premières requêtes | proposée |
| [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md) | Choisir chaque optimisation selon le matériel | proposée |
| [0171](0171-mesurer-a-partir-de-combien-de-jetons-peser-quatre-tetes.md) | Mesurer à partir de combien de jetons peser quatre têtes | proposée |
| [0172](0172-juger-les-reglages-de-lecture-sur-un-long-prompt.md) | Juger les réglages de lecture sur un long prompt | proposée |
| [0173](0173-proposer-d-arrondir-sur-six-bits-les-matrices-bf16-de-la-carte.md) | Proposer d'arrondir sur six bits les matrices BF16 de la carte | proposée |
| [0174](0174-copier-les-experts-absents-pendant-que-la-carte-calcule.md) | Copier les experts absents pendant que la carte calcule | proposée |
| [0175](0175-arrondir-sur-six-bits-par-defaut.md) | Arrondir sur six bits par défaut | proposée |
| [0176](0176-garder-plus-de-positions-sur-la-carte.md) | Garder plus de positions sur la carte quand elle a de la place | proposée |
| [0177](0177-noter-les-positions-pour-64-jetons-a-la-fois.md) | Noter les positions pour 64 jetons à la fois | proposée |
| [0178](0178-enregistrer-d-avance-la-longue-passe-d-un-passage-recopie.md) | Enregistrer d'avance la longue passe d'un passage recopié | proposée |
| [0179](0179-choisir-la-recurrence-etalee-sans-les-matrices-cooperatives.md) | Choisir la récurrence étalée sans les matrices coopératives | proposée |
| [0180](0180-remplir-l-arene-a-la-vitesse-de-la-memoire.md) | Remplir l'arène à la vitesse de la mémoire | proposée |
| [0181](0181-reprendre-un-prompt-en-son-milieu.md) | Reprendre un prompt en son milieu | proposée |
| [0182](0182-mesurer-les-matrices-cooperatives.md) | Mesurer les matrices coopératives avant de les employer | proposée |
| [0183](0183-donner-plus-de-place-aux-copies-des-prompts-courts.md) | Donner plus de place aux copies des prompts courts | proposée |
| [0184](0184-lire-d-abord-ce-que-les-passes-attendent.md) | Lire d'abord ce que les passes attendent | proposée |
| [0185](0185-creer-les-pipelines-des-tests-au-premier-usage.md) | Créer les pipelines des tests à leur premier usage | proposée |
| [0186](0186-partager-un-bloc-entre-les-invocations-d-un-groupe.md) | Partager un bloc entre les invocations d'un groupe | proposée |
| [0187](0187-ne-lire-que-les-scores-des-jetons-possibles.md) | Ne lire que les scores des jetons possibles | proposée |
| [0188](0188-chronometrer-chaque-etape-sur-demande.md) | Chronométrer chaque étape sur demande | proposée |
| [0189](0189-arrondir-les-activations-dans-le-produit.md) | Arrondir les activations des experts dans le produit qui les calcule | proposée |
| [0190](0190-compter-le-tronc-arrondi-en-memoire-unifiee.md) | En mémoire unifiée, compter le tronc à sa taille arrondie et lui donner la place | proposée |
| [0191](0191-calculer-les-matrices-arrondies-par-metal.md) | Calculer les matrices arrondies du tronc par Metal | proposée |
| [0192](0192-piloter-les-puces-apple-par-metal-par-defaut.md) | Piloter les puces Apple par Metal par défaut | proposée |
| [0193](0193-donner-un-pipeline-a-chaque-sous-passe-de-l-attention-creuse.md) | Donner un pipeline à chaque sous-passe de l'attention creuse | proposée |
| [0194](0194-lire-huit-lignes-cote-a-cote-sur-metal.md) | Lire huit lignes côte à côte dans les produits Metal | proposée |
| [0195](0195-lire-tous-les-scores-sur-metal.md) | Lire tous les scores sur Metal | proposée |
| [0196](0196-mesurer-combien-de-jetons-un-groupe-prend-ensemble.md) | Mesurer combien de jetons un groupe prend ensemble | proposée |
| [0197](0197-tenir-plusieurs-conversations-sans-rien-prendre-a-une-seule.md) | Tenir plusieurs conversations sans rien prendre à une seule | proposée |
| [0198](0198-calculer-plusieurs-conversations-dans-une-passe.md) | Calculer plusieurs conversations dans une même passe | proposée |
| [0199](0199-repondre-a-plusieurs-demandes-a-la-fois.md) | Répondre à plusieurs demandes à la fois | proposée |
| [0200](0200-proposer-les-reglages-qui-changent-les-reponses.md) | Proposer les réglages qui changent les réponses, avec leur coût | proposée |
| [0201](0201-noter-une-machine-par-un-echange-type.md) | Noter une machine par la vitesse d'un échange type | proposée |
| [0202](0202-proposer-des-modeles-verifies.md) | Proposer des modèles d'une liste vérifiée, classés pour la machine | proposée |
| [0203](0203-ouvrir-sur-le-banc-d-essai.md) | Ouvrir LocalMind sur un mode banc d'essai | proposée |
| [0204](0204-calculer-les-matrices-arrondies-par-cuda.md) | Calculer par CUDA les matrices arrondies du tronc, sur six bits par défaut | proposée |
| [0205](0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md) | Calculer sur la carte les experts d'un prompt, même quand l'arène n'est pas lue par elle | proposée |
| [0206](0206-piloter-les-cartes-nvidia-par-cuda-par-defaut.md) | Piloter les cartes NVIDIA par CUDA par défaut | proposée |
| [0207](0207-lire-d-avance-sur-le-disque-les-experts-du-bloc-suivant.md) | Lire d'avance sur le disque les experts probables du bloc suivant d'un prompt | proposée |
| [0208](0208-garder-l-arene-au-processeur-quand-peu-d-experts-sont-en-memoire.md) | Garder l'arène au processeur quand la plupart des experts ne sont dans aucune des deux mémoires | proposée |
| [0220](0220-partager-les-copies-d-un-prompt-avec-le-processeur.md) | Partager les copies d'experts d'un prompt avec le processeur | proposée |
