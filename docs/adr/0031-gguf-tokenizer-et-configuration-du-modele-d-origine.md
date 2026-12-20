# 0031. Prendre le tokenizer et la configuration d'un GGUF dans le dépôt du modèle d'origine

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #10, #145

## Contexte

Un dépôt de fichiers GGUF (`bartowski/Mistral-7B-Instruct-v0.3-GGUF`) contient une dizaine de quantifications du même
modèle, sans `tekken.json` ni `tokenizer.model.v3`, et sans `params.json`. L'[ADR 0019](0019-lire-les-gguf-des-modeles-denses.md)
interdit de lire le tokenizer dans les métadonnées du fichier : les ids de `mistral-common` sont la référence, et le tokenizer
de llama.cpp s'en écarte sur certains textes. Les fenêtres d'attention par couche ne sont pas non plus dans les métadonnées.

Il faut donc, pour exécuter un tel fichier, dire lequel des fichiers du dépôt est voulu, et d'où viennent le tokenizer et la
configuration.

## Décision

- Un fichier se désigne par `propriétaire/dépôt:quantification` (`bartowski/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M`), la
  quantification étant le dernier segment du nom du fichier (`...-Q4_K_M.gguf`, `....Q4_K_M.gguf`), sans tenir compte de la
  casse. Un dépôt désigné sans quantification est listé avec les siennes, et rien ne se télécharge. Un fichier en plusieurs
  parties n'est pas pris en charge.
- Le téléchargement va dans un répertoire par quantification, `propriétaire--dépôt--quantification` : les noms de dépôt du hub ne
  contiennent jamais `--`, ce qui permet de retrouver le nom. Il contient le fichier GGUF, le tokenizer et la configuration.
- La configuration (`params.json`, sinon `config.json`) vient du dépôt du modèle d'origine ; le tokenizer (`tekken.json`,
  `tokenizer.model.v3`) vient du dépôt de quantifications s'il l'a, sinon du modèle d'origine. Le dépôt d'origine est le nom du
  dépôt sans `-GGUF`, sous `mistralai/`, pour les familles de Mistral AI (Mistral, Ministral, Magistral, Devstral, Codestral,
  Pixtral, Mixtral). Pour un autre nom, rien n'est déduit : le modèle est listé avec la raison et ne se télécharge pas.
- La table des tenseurs vient de l'en-tête du fichier, lu par requêtes partielles (de 1 à 64 Mio) : l'interface la montre
  avant le téléchargement, comme pour les safetensors.

## Alternatives écartées

- **Lire le tokenizer dans le GGUF** : écarté par l'ADR 0019 (ids différents de `mistral-common`).
- **Un champ « dépôt d'origine » à saisir** : une étape de plus pour un cas où le nom suffit ; elle pourra s'ajouter si des
  dépôts d'autres éditeurs ou d'autres noms le demandent.
- **Un seul répertoire par dépôt** : changer de quantification obligerait à supprimer le fichier précédent, et le moteur refuse
  un répertoire qui en contient plusieurs (le choix serait ambigu).

## Conséquences

Un modèle quantifié se télécharge en un clic dans l'interface une fois sa quantification choisie, avec le tokenizer qui a servi
à le vérifier. La règle sur le nom du dépôt est une heuristique : un dépôt dont le nom ne suit pas la convention n'est pas
exécutable tant qu'elle n'est pas étendue.
