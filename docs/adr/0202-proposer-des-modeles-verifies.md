# 0202. Proposer des modèles d'une liste vérifiée, classés pour la machine

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #600, #604

## Contexte

Après un banc d'essai, on veut savoir quel modèle télécharger, et sous quelle quantification. Le hub en propose des milliers. La plupart ne tournent pas avec LocalMind (architecture, format), et rien dans leur nom ne le dit : les fichiers GGUF de Ministral 3, par exemple, annoncent une architecture que le moteur ne lit pas, alors que le dépôt d'origine se lit.

## Décision

- **Une liste courte, écrite dans le code** (`lm.suggest`, `shelf()`), de dépôts dont chaque quantification a été vérifiée avec `--inspect`. Elle est ordonnée du modèle le plus capable au moins capable. Cet ordre est notre choix, il n'est pas mesuré.
- **Le plan décide** : chaque entrée est inspectée sur le hub (quelques mégaoctets au plus, gardés pour la session), puis placée sur la machine par `lm.plan`, avec les débits mesurés. Viennent d'abord les modèles d'allure au moins correcte (5 jetons par seconde), du plus capable au moins capable, puis les lents, puis ceux que la machine ne peut pas exécuter, avec la raison.
- **Une quantification par modèle** : la moins compressée qui soit fluide, sinon correcte, sinon la plus rapide. Les autres sont listées.
- **La mémoire compte au repos** : 70 % de la mémoire vive et 95 % de celle de la carte, ou ce qui est libre si c'est plus. Un navigateur ouvert ne doit pas faire croire que rien ne convient. Le chargement, lui, juge sur la mémoire du moment.
- **Les modèles ne sont cherchés que sur demande** : proposer des modèles n'ajoute aucune requête au démarrage. Ce qui n'a pas répondu est compté (`missing`) ; les modèles déjà présents sont classés sans réseau.

- **Un en-tête se lit par petites plages** : 128 Kio par fichier safetensors, puis la longueur qu'ils annoncent, six fichiers à la fois ; la suite d'un en-tête GGUF se lit sans redemander son début. Le 2027-01-01, sur un Mac M2 et une connexion de 11 Mo/s, `--inspect` de Mistral 5 Flash passe ainsi de 31,6 s à 5,2 s, et `--suggest` prend 10 s.

## Alternatives écartées

- **Chercher sur le hub et filtrer** : des dizaines d'inspections pour quelques dépôts utilisables, dont la qualité n'est connue de personne.
- **Embarquer les tailles et les tenseurs dans le code** : réponse immédiate, mais fausse dès qu'un dépôt change.

## Conséquences

- Un nouveau modèle se propose en ajoutant une ligne à la liste, après vérification.
- Les débits annoncés sont des estimations du planificateur : l'interface le dit.
- Trois dépôts viennent d'un tiers (`bartowski`), Mistral n'ayant pas publié de version quantifiée de ces modèles.
