# Assistant e-mail avec LangGraph

Ce projet est un assistant en ligne de commande qui se connecte à une boîte e-mail via IMAP. Il utilise un graphe LangGraph pour traiter les demandes et peut lister les e-mails non lus ou afficher un extrait d'un e-mail à partir de son UID.

## Fonctionnalités

- Afficher jusqu'à cinq e-mails non lus avec leur UID, leur objet et leur expéditeur.
- Afficher les informations d'un e-mail et les 300 premiers caractères de son contenu.
- Laisser les messages non lus après leur consultation.
- Afficher les commandes disponibles si la demande n'est pas reconnue.

> **À savoir :** l'action « résumer » affiche actuellement un extrait du message. Elle ne produit pas encore de résumé avec un modèle d'IA. Le modèle `qwen3:4b` est indiqué dans le code, mais n'est pas appelé par le flux actuel.

## Fonctionnement

Chaque message saisi est envoyé au graphe, qui le dirige vers le nœud de traitement. Celui-ci reconnaît une demande de liste ou de lecture, exécute l'action IMAP correspondante et renvoie le résultat dans le terminal.

```text
Demande utilisateur → graphe LangGraph → action IMAP → réponse dans le terminal
```

Les demandes reconnues comprennent notamment :

| Action | Exemple |
| --- | --- |
| Lister les messages non lus | `list unread emails` |
| Lire un message par UID | `summarize 123` |
| Afficher l'aide | Toute autre demande |
| Quitter | `exit` ou `quit` |

## Prérequis

- Python 3.13 ou une version compatible avec le projet.
- Un compte e-mail avec l'accès IMAP activé.
- Les paramètres IMAP de votre fournisseur.

## Installation et configuration

Depuis ce dossier, installez les dépendances :

```bash
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Créez un fichier `.env` dans le dossier `LangGraph` et renseignez vos paramètres IMAP :

```dotenv
IMAP_HOST=imap.example.com
IMAP_USER=votre-adresse@example.com
IMAP_PASSWORD=votre-mot-de-passe-ou-mot-de-passe-application
```

Remplacez `IMAP_HOST` par l'adresse IMAP de votre fournisseur. Selon celui-ci, un mot de passe d'application peut être nécessaire. Ne partagez pas votre fichier `.env` et ne le commitez pas.

## Lancer l'assistant

```bash
python main.py
```

Exemple d'utilisation :

```text
You: list unread emails
You: summarize 123
You: exit
```

La liste affiche l'UID de chaque message ; utilisez cet UID pour demander son extrait.

## Démonstration

Les captures ci-dessous illustrent le projet en fonctionnement.

![Capture de la démonstration](image.png)

![Capture de la démonstration](image-1.png)

<img width="898" height="407" alt="Capture de la démonstration" src="https://github.com/user-attachments/assets/5f86afd7-0840-42dc-9656-8244dcebb46a" />
