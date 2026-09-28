# NeoLM - Journal de recherche `nlm/v_1_1_0`

**Journal de recherche pour le modèle `nlm/v_1_1_0`, ici seront présentés l'architecture, le développement, l'entraînement et les expériences autour de ce modèle.**

- **Auteur :** Arthur Merienne
- **Niveau scolaire :** Première Générale
- **Commencé en :** Mai 2026

---

## Avant de commencer

### Préambule

NeoLM est un projet personnel dont l'objectif est de comprendre comment développer un modèle de langage sans utiliser de systèmes comparables aux Transformers.

Ce projet m'a amené à explorer des domaines qui dépassent largement ce que j'étudie actuellement au lycée. Je ne prétends donc pas maitriser l'ensemble des fondements mathématiques ou théoriques que j'utilise dans ce projet. J'ai donc appris une très grande partie de ces domaines sur le tas pour réussir ce projet, cependant mon objectif n'est pas de recopier sans comprendre, j'ai donc essayé au maximum de comprendre malgré des compétences limitées.

L'objectif de ce document n'est pas de présenter NeoLM `nlm/v_1_1_0` comme une architecture révolutionnaire, ni de prétendre avoir réinventé les modèles de langage.

Il s'agit plutôt de documenter de manière honnête et la plus accessible ma démarche, comme les idées qui ont conduit à l'architecture actuelle, les choix effectués, les expériences réalisées, les erreurs rencontrées, les résultats que j'ai obtenus ainsi que les limites identifiées.

Ce document doit être considéré comme un rapport technique, un journal de recherche et une trace de l'évolution du projet.

### A propos de l'auteur

Je suis actuellement élève en première, avec la spécialité mathématiques, physique-chimie et NSI (numérique et sciences informatiques).

Mon niveau mathématique ne me permet pas de démontrer tous les concepts utilisés par NeoLM. Certaines notions présentées dans ce document seront donc volontairement expliquées à travers leur intuition et leur rôle dans le modèle plutôt qu'à travers une démonstration mathématique.

Lorsque j'utilise un concept que je ne maîtrise pas encore entièrement, je le signale explicitement plutôt que de donner l'impression d'en avoir une compréhension que je n'ai pas.

Cette différence est importante pour moi : comprendre suffisamment un concept pour l'utiliser correctement n'est pas la même chose que maîtriser toute la théorie qui se trouve derrière.

NeoLM est justement un moyen pour moi de réduire progressivement cette différence.

### Avertissement

Des outils d'IA ont été utilisés rarement au cours de ce projet, comme outil d'aide à la compréhension et à la vulgarisation de notions trop techniques pour mon niveau.

Le développement de NeoLM `nlm/v_1_1_0`, les choix d'architecture, l'implémentation, les expérimentations et l'analyse de ses résultats restent issus de mon propre travail. L'IA n'a pas été utilisée pour concevoir ou réaliser le projet à ma place.

Je peux qualifier l'utilisation de cet outil de cohérente avec l'objectif de ce projet, c'est apprendre des concepts qui dépassent largement le programme que j'étudie au lycée. L'IA a donc principalement constitué un outil pédagogique et d'assistance, et ne remplace pas la création, le développement et les tests que j'ai faits.

---

## 1.1 Premières approches

Lors de mes premières recherches, je me suis intéressé aux architectures de type Transformer, notamment à leur mécanisme d'attention.

Un problème qui m'a particulièrement intéressé est le coût de calcul de l'attention complète. Pour une séquence de longueur `n`, le nombre de relations entre les tokens augmente approximativement selon une complexité quadratique, notée `O(n²)`.

Donc, il ne s'agit pas d'une croissance exponentielle, mais d'une croissance quadratique, c'est à dire que si la longueur de la séquence est multipliée par deux alors le nombre de relations est approximativement multiplié par quatre.

Cela devient particulièrement intéressant lorsqu'on cherche à augmenter fortement la quantité de contexte du modèle.

Cette observation m'a amené à me poser une question :

    Serait-il possible de construire un modèle capable de générer du texte sans avoir à recalculer les relations entre tous les tokens du contexte ?

C'est à partir de ca que j'ai commencé à chercher des idées d'architectures alternatives.

## 1.2 Première idée : prédire le token suivant

Avant de commencer le développement de NeoLM, j'ai commencé par réfléchir à un problème beaucoup plus simple, on nous donne une suite de tokens, comment prédire le suivant ?

Par exemple :

    Le chat mange la ... → souris

    Il était une fois, une petite ... → fille

Je me suis alors intéressé à une approche permettant de réaliser cette prédiction.

Une de mes premières idées était d'utiliser un modèle basé sur les `n` derniers tokens, similaire au principe d'un modèle N-gram.

Le principe est très simple : plutôt que de prendre en compte toute la séquence précédente, le modèle ne regarde qu'un nombre fixe de tokens avant celui que l'on doit prédire.

Par exemple, avec un modèle utilisant les 3 derniers tokens :

    Le chat mange la ...

Pour prédire le token suivant, le modèle pourrait uniquement utiliser les trois derniers tokens : `chat mange la` → `souris`

Il peut alors apprendre quelles suites de tokens apparaissent fréquemment dans les données et quel token a tendance à les suivre.

Mais cette approche a une limite : la taille du contexte qui est fixe et qui ne peut pas être étendue.

Si le modèle utilise seulement les 3 derniers tokens, une information située beaucoup plus tôt dans la phrase n'est tout simplement plus accessible.

Il serait donc possible d'augmenter `n` pour donner au modèle davantage de contexte. Mais, cela pose rapidement un autre problème : plus `n` augmente, plus le nombre de séquences différentes possibles augmente.

Avec un vocabulaire de taille `V`, le nombre de séquences possibles de longueur `n` est d'environ :

$$V^n$$

Par exemple, avec un vocab de 10 000 tokens, un modèle utilisant 3 tokens doit déjà distinguer ce nombre de séquences :

$$10,000^3 = 10^{12}$$

Il devient donc très difficile voire impossible de simplement mémoriser les associations entre toutes ces séquences et les tokens qui peuvent les suivre, surtout lorsque l'on souhaite utiliser un contexte plus long.

Cette approche était donc intéressante pour comprendre le problème de la prédiction du token suivant, mais elle n'était pas adaptée à l'objectif que je cherchais à atteindre.

Puis plusieurs de mes idées essayaient d'utiliser le systeme N-gram de manière différente, mais toutes se sont soldées par un echec.

## 2 Naissance de NeoLM `nlm/v_1_1_0`

NeoLM est née au moment ou j'ai compris qu'il fallait que je change d'approche pour se rapprocher de choses qui marchent déjà tout en attaquant le problème par un autre angle.

*Attention : Je ne parlerai pas de NeoLM `nlm/v_1_0_0` qui est une version moins optimisée de `nlm/v_1_1_0`. Je traiterai le sujet comme si `nlm/v_1_1_0` était le premier modèle.*

## 3 L'architecture

## 3.1 Le tokenizer BPE

Le tokenizer est l'élément clé de n'importe quel LLM. Il permet de convertir un texte en nombres. Il existe 3 grandes approches de tokenisation pour le langage :

- **Character tokenizer :** Convertit chaque caractère en un ID. Cette approche est peu efficace car un caractère isolé ne porte pas de sens et génère des séquences de tokens très longues.
- **Word tokenizer :** Convertit chaque mot entier en un ID. Cette méthode est également inefficace, car la taille du dictionnaire explose rapidement (rien qu'en français, il existe plus de 950 000 formes fléchies distinctes).

C'est là qu'intervient le tokenizer BPE (Byte Pair Encoding). Au lieu de découper la séquence en mots ou en caractères, il la découpe en sous-mots (subwords) basés sur leur fréquence d'apparition.

Pour la phrase : *"C'est incroyablement simple"*

**1. Character tokenizer :** (Séquence trop longue, pas de sens par jeton)
```text
C  '  e  s  t     i  n  c  r  o  y  a  b  l  e  m  e  n  t     s  i  m  p  l  e
3  8  5 19 20  0  9 14  3 18 15 25  1  2 12  5 13  5 14 20  0 19  9 13 16 12  5
```

**2. Word tokenizer :** (Dictionnaire géant pour stocker chaque variante de mot)
```text
      C'est          incroyablement         simple  
     [1042]              [85412]            [3104]
```

**3. BPE tokenizer :** (Découpage optimal en sous-mots fréquents)
```text
      C'est          incroyable     ment    simple  
     [1042]            [4512]      [821]    [3104]
```
*(Le BPE isole le suffixe récurrent `ment` et conserve la racine `incroyable`. Si le texte contenait "faiblement", il réutiliserait le token `ment` sans encombrer le vocabulaire).*

Pour NeoLM, j'ai donc choisi d'utiliser le BPE. Le code de ce tokenizer est consultable ici : [tokenizer_v_1_1_0.py](/motor/models/v_1_1_0/tokenizer_v_1_1_0.py). Pour des raisons de facilité, je ne l'ai pas développé moi meme je l'ai simplement modifié pour qu'il fonctionne avec `nlm/v_1_1_0`. Le lien du répo original est [ici](https://github.com/ThePixelCrafted/chatgpt_de_zero/blob/main/pxl_gpt/tokenizer.py).

Donc maintenant, on peut transformer n'importe quelle chaine de caractères en une liste de nombres entiers : `Le chat ne dort pas` → `[4241, 19280, 2901, 74744, 4619]`.

## 3.2 Les embeddings

Maintenant, qu'on a transformé les chaines de caractères en `ids`, il faut que chaque token soit représenté par une multitude de nombres.

Car actuellement, si on en croit ce qui est retourné par le tokenizer :
- `chat` : token `4241`
- `incroyable` : token `4512`

Alors `chat` < `incroyable`.

Si l'on conserve directement ces IDs comme représentation des tokens, la valeur numérique de l'ID n'a aucune signification sémantique. Par exemple, le fait que `4241` < `4512` ne signifie absolument pas que `chat` est "inférieur" à `incroyable`.

Au lieu de représenter un token par un seul nombre, on va le représenter par un vecteur. Chaque nombre de cette liste représente une "coordonnée" ou une caractéristique abstraite du mot (sa thématique, s'il s'agit d'un animal, son genre, sa temporalité...).

Ces nombres ne sont pas fixes et sont ajustés et modifiés tout au long de l'entraînement pour que les mots qui ont un sens proche se retrouvent côte à côte dans cet espace mathématique.

Si on schématise avec seulement 3 caractéristiques (en réalité, un `nlm/v_1_1_0` utilise des centaines de dimensions) :

| Token | Dimension 1 (Est un animal) | Dimension 2 (Est positif) | Dimension 3 (Est un verbe) |
| :--- | :---: | :---: | :---: |
| **chat** | `0.95` | `0.10` | `0.02` |
| **souris** | `0.91` | `0.05` | `0.01` |
| **mange** | `0.01` | `0.00` | `0.98` |
| **incroyable**| `0.00` | `0.89` | `0.05` |

Grâce à ces listes de nombres, le modèle comprend instantanément que **chat** et **souris** sont très proches, car leurs coordonnées sur la dimension "animal" sont presque identiques.

Dans cet exemple, les dimensions sont volontairement présentées de manière simple comme des caractéristiques compréhensibles pour faciliter l'explication. Mais dans le véritable modèle, les dimensions d'un embedding n'ont généralement pas une signification aussi simplement interprétable. Leur représentation est apprise automatiquement pendant l'entraînement.

Dans le modèle cette couche est de dimension `vocab_size x embedding_dim` ou `vocab_size` représente la taille du vocabulaire du tokenizer et `embedding_dim` la taille des embeddings.

Donc le tokenizer produit : 

`[4241, 19280, 2901, 74744, 4619]`

L'embedding transforme chaque ID en vecteur :

               embedding_dim
    ←--------------------------------→
    [4241] → [0.13, -0.42, ..., 0.71]       ↑
    [19280] → [-0.08, 0.21, ..., -0.34]     |  vocab_size
    [4619] → [0.48, -0.01, ..., -0.45]      ↓

Directement dans le modèle, les embeddings sont implémentés avec cette ligne :

```python

self.embeddings = nn.Embedding(
    num_embeddings=self.vocab_size,
    embedding_dim=self.embedding_dim
).to(self.device)

```

Donc à partir de maintenant, NeoLM ne manipule plus directement les sous mots mais des vecteurs qui représentent ces mots.

## 3.2 ContextNN

Maintenant, nous cherchons à trouver le token le plus probable après une suite de tokens, pour cela mon idée est d'avoir le même concept que les embeddings mais adapté pour le contexte. Dans NeoLM `nlm/v_1_1_0`, il y a `number_context` vecteurs de `context_vector_dim` dimensions.

A l'inverse des embeddings pour les tokens, NeoLM `nlm/v_1_1_0` construit la représentation du contexte grace à une boucle itérative. 

On donne à un réseau de neurones deux choses :
- L'embedding du token actuel
- Les `number_context` vecteurs de contextes

Puis ce même réseau nous retourne deux choses :
- `delta` : Les modifications à apporter aux vecteurs de contexte actuels
- `gamma` : A quel point on applique ces modifications.

Si on regarde cela de manière plus technique, il y a 3 briques dans le `ContextNN` :

### Le modèle partagé 

Je l'ai nommé `shared_model` car c'est grace à cette première partie que les informations sont traitées avant d'être envoyées dans les deux réseaux spécialisés.

Le role de ce modèle partagé est de récupérer l'embedding du token actuel et les vecteurs de contextes, il recoit donc en entrée :

`embeddings_dim` + `num_contexts` * `context_dim`

Puis retourne en sortie de taille `hidden_dim`.

L'architecture exacte du modèle partagé est :

```mermaid
flowchart TD
    A[token_embedding] --> C[Concaténation]
    B[context_vectors] --> C[Concaténation]

    C --> D[nn.Linear]
    D --> E[nn.GELU]
    E --> F[nn.Dropout]

    F --> G[shared_output]
```

Avec :
1. `token_embedding` : Embedding du token actuel
2. `context_vectors` : Les vecteurs de contexte actuel
3. `Concaténation` : Fusionne les deux entrées en un seul objet
4. `nn.Linear` : Couche de neurones qui effectuent l'opération :
$$Y = X \cdot W + b. $$
Cette couche permet de transformer l'entrée (de taille `input_dim`) vers un espace de taille différent (`hidden_dim`). 

5. `nn.Gelu` : Cette fonction est non linéaire, grâce à des recherches, j'ai appris qu'elle permettait d'apprendre le language et ses relations complexes, ce qu'une fonction d'activation `nn.Linear` n'aurait  pas été capable de faire.

![alt text](https://docs.pytorch.org/docs/2.14/_images/GELU.png)

Gelu est également un choix que j'ai privilégié car elle évite le souci des neurones morts en laissant passer légèrement les valeurs proches de zéro.

![alt text](https://docs.pytorch.org/docs/2.14/_images/ReLU.png)

6. `nn.Dropout` : Cette couche est nécessaire uniquement pendant l'entraînement et permet de couper une partie des neurones du réseau pour éviter le surapprentissage. Le dropout est désactivé pendant l'inférence du modèle.

Dans le code du modèle, cela est écrit dans la class `ContextNN`, sous la forme :

```python
input_dim = self.embedding_dim + self.num_contexts * self.context_dim

self.shared_model = nn.Sequential(
    nn.Linear(input_dim, hidden_dim),
    nn.GELU(),
    nn.Dropout(p=0.1)
)
```

### Delta head

La sortie du `shared_model` est ensuite envoyée vers deux "têtes" différentes (j'ai nommé cela des "tetes" car ce sont deux sorties indépendantes, avec chacune leur utilité). La première est appelée `delta_head`.

Son rôle est de produire une nouvelle représentation des vecteurs de contexte à partir des informations analysées par le `shared_model`.

Dans le code, cette tête est définie de la manière suivante :

self.delta_head = nn.Linear(
    hidden_dim,
    num_contexts * context_dim
)

Le shared_model produit un vecteur de taille hidden_dim.

La delta_head transforme ensuite ce vecteur en la taille :

`number_context` * `context_vector_dim`

Ces vecteurs correspondent aux `number_context` vecteurs de contexte, chacun composé de `context_vector_dim` dimensions.

Mais attention, le `delta_head` ne modifie pas directement les vecteurs de contexte actuels. Elle produit plutôt une proposition de nouvel état pour ces vecteurs.

On peut ainsi résumer son rôle par :

    La delta_head détermine vers quel nouvel état les vecteurs de contexte pourraient évoluer après l'observation du token actuel.

Elle ne décide cependant pas seule si cet état doit remplacer fortement ou faiblement l'état précédent. Cette décision est confiée à la seconde tête.

### Gamma head

La seconde tête est appelée `gamma_head`.

Alors que la `delta_head` produit une proposition de nouvel état du contexte, la `gamma_head` détermine la quantité d'information provenant de l'ancien contexte qui doit être conservée.

Elle est définie dans le code par :

```python
self.gamma_head = nn.Linear(
    hidden_dim,
    num_contexts * context_dim
)
```

Comme la `delta_head`, elle reçoit la sortie du `shared_model` et transforme ce vecteur en la taille :

`number_context` * `context_vector_dim`

Cependant, les valeurs produites par une couche `nn.Linear` peuvent être négatives, positives ou avoir une amplitude arbitraire. Or, je veux utiliser gamma comme un coefficient permettant de contrôler la proportion d'ancien et de nouveau contexte.

C'est pour cela que j'applique une fonction sigmoïde :

```python
gamma = torch.sigmoid(gamma)
```

La sigmoïde transforme chaque valeur en un nombre compris entre 0 et 1 :

![alt text](https://cdn.educba.com/academy/wp-content/uploads/2021/11/4-6.png)

Grâce à cette tête, chaque dimension de chaque vecteur de contexte possède son propre coefficient gamma.

## 3.3 Mise à jour du contexte

Maintenant, nous savons exactement comment mettre à jour le contexte en fonction du contexte actuel et du token actuel.

L'étape avant de pouvoir prédire le prochain token est de préparer l'entrée. Pour cela, imaginons une entrée : `Le chat mange la souris`, le tokenizer la transforme en IDs : `[16762, 2672, 16921, 43612, 36710]`. 

La dernière étape avant de pouvoir correctement batir le contexte et de définir à zero, `number_context` vecteurs de `context_vector_dim` dimensions.

Puis on execute une boucle sur chaque token :

1. On récupère l'embedding, et on envoie au `ContextNN` l'embeddings et les vecteurs de contextes. `ContextNN` nous renvoie donc `deltas` et `gamma` :

```
deltas, gamma = self.context_model_nn(
    token_embed,
    self.context_vectors
)
```

2. Grâce à `deltas` et `gamma`, on peut modifier les vecteurs de contextes grâce à :

```python
self.context_vectors = (
    gamma * self.context_vectors
    + (1.0 - gamma) * deltas
)
```

3. Pour éviter tout problème, on normalise les vecteurs de contextes pour éviter qu'ils explosent et que les valeurs deviennent extrêmes :

```python
self.context_vectors = self.context_norm(
    self.context_vectors
)
```

La mise à jour complète du contexte est ensuite réalisée avec :

self.context_vectors = (
    gamma * self.context_vectors
    + (1.0 - gamma) * deltas
)

Si une valeur de `gamma` est proche de 1, l'ancien état est principalement conservé et si une valeur de `gamma` est proche de 0, la nouvelle représentation devient dominante.

Avec une valeur intermédiaire, le nouveau contexte est une combinaison des deux.

Au départ, je n'avais pas implémenté de `gamma_head`, donc `delta_head` devait apprendre à changer le contexte et à quel point le changer, en séparant les deux, on obtient de bien meilleurs résultats !

Les deux sorties sont donc complémentaires car l'une fournit le contenu du nouvel état, alors que l'autre contrôle à quel point il faut l'intégrer dans l'état existant.

## 3.4 Le decoder

Maintenant, que j'ai trouvé un moyen de créer une représentation du contexte (même si cette méthode présente de très grosses limites), il faut donc trouver comment transformer ce contexte en probabilité sur chaque token du vocabulaire. 

L'objectif est d'obtenir pour chaque token du vocabulaire un score permettant ensuite de calculer la probabilité qu'il soit le prochain token. Par exemple, `Le chat mange la ...`, on aura  donc :

    souris → 0.079 de chance que ce token vienne après
    nourriture -> 0.05512 de chance que ce token vienne après
    petite -> 0.000548 de chance que ce token vienne après
    est -> 0.0007571 de chance que ce token vienne après
    ...

Dans `nlm/v_1_1_0`, le décodeur a un rôle très important car c'est lui l'élément qui prend la décision final. Il prend les vecteurs de contexte et les traduit en prédictions sur le vocabulaire.

Contrairement à un Transformer classique (comme GPT) ou le décodeur prend en entrée les embeddings des jetons mis à jour, dans `nlm/v_1_1_0` le décodeur prend en entrée tous les vecteurs de contexte.

L'architecture du decodeur est d'après mes recherches nommée **Perceptron Multicouche** ou MLP en anglais car il est constitué d'une couche d'entrée (input), de couches cachées (hidden layers) et d'une couche de sortie (output).

Le décodeur reçoit en entrée les vecteurs de contextes puis en repète cette opération `decoder_hidden_dims` fois :

1. `nn.Linear` : Mélange et combine les informations pour extraire les structures abstraites.
2. `nn.LayerNorm` : Permet de stabiliser l'entraînement pour éviter des valeurs gigantesques ou minuscules
3. `nn.GELU` : Comme dans le `shared_model`, cette fonction introduit une non-linéarité dans le réseau. Ce qui permet d'apprendre des transformations plus complexes qu'une succession de couches linéaires. Car sans fonction d'activation non linéaire, plusieurs couches `nn.Linear` successives resteraient équivalentes à une seule transformation linéaire.
4. `nn.Dropout` : Cette couche est nécessaire uniquement pendant l'entraînement et permet de couper une partie des neurones du réseau pour éviter le surapprentissage. Le dropout est désactivé pendant l'inférence du modèle.

Puis, j'ai fini par ajouter une couche qui projette sa dernière représentation cachée vers la taille du vocabulaire.

La sortie est nommée `logits`, et représente les scores bruts pour chaque token du vocabulaire. Donc plus le score de ce token est élevé, plus ce token a de chance pour être le suivant.

## 4 L'inférence

L'inférence est l'étape cruciale, c'est cette étape qui permet à NeoLM `nlm/v_1_1_0` de générer du texte.

Déjà, on tokenize l'input, donc imaginons que `Le chat mange la souris` on aura : `[16762, 2672, 16921, 43612, 36710]`.

Maintenant, que le texte est transformé en liste d'IDs de token, on peut passer à la création du contexte :

1. On initialise `number_context` vecteurs de contexte à 0 avec la dimension `context_vector_dim`
2. Puis on boucle sur chaque token pour récupérer `delta` et `gamma`, et on met à jour les vecteurs de contexte.
3. Une fois tout les token de la séquence d'entrée bouclé, on envoie dans `decoder` les vecteurs de contexte et on récupère `logits`.
4. Or les `logits` ne sont pas utilisables et ne représentent pas les vraies probabilités, c'est pour cela que l'on passe `logits` dans la fonction nommée **softmax** : 

![alt text](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTkZ-giONgi1bg3dBFS_XPVc7CNjGmVcHFIylraQabpvg&s=10)

Dans le code directement, cela représente : 

```python
probs = torch.softmax(
    logits / temperature,
    dim=-1
)
```

La `temperature` influence la génération est la créativité du modèle. Effectivement, lorsque `temperature` est bas (par exemple `0.2`), les écarts entre les scores augmentent et le modèle choisit toujours le token le plus évident. A l'inverse, si `temperature` est haut (par exemple `1.2`), les écarts entre les scores diminuent et donc le modèle devient plus "créatif" mais il y a plus de chance qu'il dise n'importe quoi.

5. Maintenant, qu'on a `probs`, on applique un filtre nommé `topk`, on va garder les `k` tokens les plus probables pour éviter que le choix aléatoire tombe sur un token qui n'a rien à voir avec l'input.

Dans le modèle, on retrouve : 

```ptyhon
values, indices = torch.topk(
    probs,
    topk,
    dim=-1
)
```

Ici : 
- `value` représente les probabilités de ces `k` tokens les plus probables
- `indices` représente les identifiants (IDs de token) de ces `k` tokens les plus probables

6. On renormalise les probabilités des `k` tokens les plus probables, car en ayant supprimé le reste du vocabulaire, le total n'est plus égal à 100% ! :

```ptyhon
values = values / values.sum(
    dim=-1,
    keepdim=True
)
```

7. C'est ici qu'on choisit aléatoirement un des tokens les plus probables en prenant compte leur probabilité de suivre :

```ptyhon
sampled_index = torch.multinomial(
    values,
    num_samples=1
)
```

8. On récupère l'ID réel du token gagnant qui a été pioché aléatoirement :

```python
next_token = indices[0, sampled_index.item()].item()
```

---

On peut donc comme ça boucler autant de fois que l'on veut à condition de juste actualiser le contexte car on a ajouté un nouveau token à la séquence !

On obtient donc une liste d'IDs, pour transformer cette sortie en texte compréhensible , on la décode grâce à notre tokenizer.

## 5 Boucle d'entraînement

Après pas mal de temps à coder l'architecture de NeoLM `nlm/v_1_1_0`, il faut l'entrainer.

L'entraînement ici consiste à présenter au modèle une grande quantité de texte et à lui demander pour chaque token de prédire le token suivant.

L'objectif est donc de modifier progressivement les paramètres du modèle afin que ses prédictions se rapprochent des tokens réellement présents dans le corpus.

### 5.1 Chargement du corpus

Pour entrainer NeoLM `nlm/v_1_1_0`, j'ai choisi d'utiliser un corpus composé de fichiers en `.txt`.

Le programme parcourt le dossier donné en entrée et récupère automatiquement les fichiers présents qui vont être utilisés.

Ensuite, chaque fichier est lu puis est encodé par le tokenizer pour être transformé en suite d'IDs de tokens :

```python
with open(file_path, "r", encoding="utf-8") as f:
    text_content = f.read()

if not text_content.strip():
    continue

corpus = self.tokenizer.encode(text_content)
```

### 5.2 Découpage des données

Les fichiers contiennent énormément de tokens. Je les découpe en séquences plus petites de taille `context_length`.

Le modèle va donc traiter des groupes de `context_length` tokens à la fois, avec le token suivant utilisé comme cible.

Les séquences sont ensuite mélangées avant l'entraînement afin que le modèle ne voie pas systématiquement les mêmes séquences dans le même ordre. J'ai quand même rendu le mélange facile à reproduire grâce à une seed. Cela permet de retrouver le même ordre lors de la reprise d'un entraînement interrompu.

### 5.3 Batching

Plutôt que de traiter les séquences une par une, je les regroupe en plusieurs lots appelés **batches**.

Cela permet de mieux utiliser les capacités de calcul du GPU et d'accélérer l'entraînement.


### 5.4 Construction du contexte

Comme vu dans `3.3 Mise à jours du contexte`, on construit le contexte de chaque séquence.

### 5.5 Prédiction et calcul de l'erreur

Après chaque mise à jour contexte, celui-ci est envoyé au `decoder` pour d'obtenir les prédictions sur tout le vocabulaire.

Le modèle compare ensuite sa prédiction avec le vrai token suivant présent dans les données.

Pour mesurer cette différence, j'utilise `CrossEntropyLoss`.

L'erreur obtenue sur les différents tokens est accumulée puis moyennée pour obtenir la loss du batch.

### 5.6 Mise à jour du modèle

(→ Je ne maitrise pas le sujet suffisamment pour pouvoir fournir des détails ou connaitre en profondeur les maths derrière !)

Une fois la loss calculée, on effectue une rétropropagation afin de déterminer comment les paramètres du modèle doivent être modifiés.

L'`optimizer` utilise ensuite ces gradients pour mettre à jour les paramètres de NeoLM.

J'utilise également un `gradient clipping` afin d'éviter qu'une mise à jour extrêmement importante déstabilise l'entraînement.

Le cycle est donc simplement :

    Token → Contexte → Prédiction → Loss
                            ↓
                        Rétropropagation
                            ↓
                    Mise à jour du modèle

Ce processus est répété sur l'ensemble du corpus.

### 5.7 Suivi de l'entraînement

Pendant l'entraînement, je récupère plusieurs informations pour suivre l'évolution du modèle : la loss, la perplexité, la vitesse de traitement, le nombre de tokens traités ainsi que l'utilisation de la mémoire GPU.

### 5.8 Reprise et sauvegardes

Les entraînements sont très longs, j'ai donc ajouté un système pour reprendre l'entraînement à partir d'un step précis.

Des sauvegardes complètes sont faites tous les `20 000` steps environ pendant l'entraînement.

Cela évite de devoir recommencer tout l'entraînement en cas d'interruption et permet aussi de conserver différentes versions du modèle pour comparer les résultats.

### 5.9 Fin d'une époque

L'entraînement de `nlm/v_1_1_0` est donc une boucle assez simple : le modèle lit des séquences de tokens, construit progressivement son contexte, prédit les tokens suivants, mesure ses erreurs puis ajuste ses paramètres pour essayer de réduire ces erreurs à la prochaine étape.

## 6 Entraînement

Maintenant, que l'architecture et la boucle d'entrainement est fixée, j'ai donc décidé de commencer l'entrainement du modèle.

*Note : Initialement, un simple train pour de la complétion était prévu, mais avec du recul et vu les résultats en complétion que le modèle a fournis, je me suis senti obligé d'essayer de le fine-tuner pour en faire un chatbot.*

La première phase de l'entrainement se nomme "pré-training" (pré-entrainement). Durant cette étape, le modèle n'apprend pas à répondre comme un chatbot, à l'inverse c'est à ce moment-là qu'il apprend la langue (orthographe, conjugaison, grammaire, vocabulaire, sémantique, construction des phrases etc...), c'est aussi pendant cette phase que le modèle va acquérir de la connaissance.

### 6.1 Pré-training

*Note : Avant le pré-entrainement complet du modèle, j'ai procédé à un test pour voir si le modèle apprenait vraiment, c'était le cas. Je n'expliquerai pas cette étape qui n'apporte aucune information importante.*

Pour l'entraînement, j'ai décidé de configurer le modèle avec ces hyperparamètres :
- `vocab_size` = 12 000 : Le tokenizer possède donc un vocabulaire de 12 000 tokens
- `embedding_dim` = 512 : Chaque token est représenté par 512 nombres
- `number_context` = 24 : Il y a 24 vecteurs de contextes
- `context_vector_dim` = 256 : Chaque vecteur de contexte possède 256 dimensions
- `context_nn_hidden_dim` = 1024 : Le réseau `ContextNN` à une couche cachée de taille 1024
- `context_length` = 256 : Le modèle est entraîné pour traiter des séquences de 256
- `decoder_hidden_dims` = [4096, 2048, 1024] : Les tailles des couches cachées du `decoder` sont de 4096 puis de 2048 puis de 1024 

J'ai ensuite décidé d'entraîner le modèle sur +/- 13,5 Go de textes :
- `54,6 Mo` sur le dataset `claire` : Textes variés, conversations variées.
- `4,78 Go` sur le dataset `GallicaMonographies` : OCR
- `1,36 Go` sur le dataset `gutenberg` : Livres de la littérature francaise
- `7,38 Go` sur le dataset `wikipedia` : Encyclopédie

Pour cet entraînement, je vais utiliser cette machine :
- `i5 12400F` : Processeur
- `4060 8go VRAM` : Carte graphique
- `48go RAM DDR4` : Ram disponible
- `2To de SSD NVME` : Stockage (ici ou est stocké le projet ainsi que le dataset)
- `1To de HDD` : Stockage réseau (ici ou sont stockées les sauvgardes du modèle pendant l'entrainement)

Avec cette configuration, j'ai donc entrainé le modèle avec un `batch_size` de `64`.

*A l'heure ou j'écris cette ligne (23/09/26), l'entraînement est toujours en cours depuis plus de `120h`. Je continue de publier les avancées du modèle.*

#### Logs d'entraînement

Voici un tableau avec les différents exemples de génération selon le nombre de steps effectués.

Pour l'exemple d'une génération, l'input sera marqué en **gras**, donc tout ce qui ne l'est pas sont des tokens générés par le modèle avec un top-k de 15 et une température de 0.75.

Pour chaque checkpoint, le même prompt est utilisé : **Les découvertes scientifiques du XIXe siècle ont permis**

Les générations sont limitées à 100 tokens. Pour chaque checkpoint, cinq générations sont produites avec exactement le même prompt et les mêmes paramètres de génération. Une génération est dans le tableau pour permettre d'observer l'évolution du modèle.

Les observations dans ce tableau sont mes interprétations des générations produites par le modèle et non pas un test officiel de ses capacités.

| Epoch | Step     | Génération d'exemples sur 100 tokens | Observations |
|-------|----------|-------------------------------------------------|-------|
| 0     | 100063   | **Les découvertes scientifiques du XIXe siècle ont permis** de faire des trucs sur un truc comme ça et puis [noise] il y avait une question de euh des petits des questions de d'autres choses qui se sont très bons euh et qui qui sont pas très très très très très très très très  | Le modèle balbutine, répete, et utilise un vocabulaire très pauvre. Un comportement plutôt classique pour le début de l'entrainement |
|0|500025| **Les découvertes scientifiques du XIXe siècle ont permis** de faire usage de la france avec les deux puissances et les habitants de l'europe. \na propos de l'étude, le général barra, d'après les études du roi, avait été le siège français par le roi de france. le roi de france, qui ne | Apparition d'une structure grammaticale basique, mais le sens reste incompréhensible. |
|0|1000057| **Les découvertes scientifiques du XIXe siècle ont permis** d'indiquer que les deux autres sont les plus importantes de tous les états voisins de l'asie, mais qui n'ont plus aucun rapport à la philosophie humaine. il est très curieux de dire que la philosophie de notre-dame du saint-cœur n'a pas été plus | Le vocabulaire s'enrichit (par exemple : "philosophie humaine") |
|0|1500040| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir une idée de la nécessité d'une œuvre de l'angleterre pour les sciences et les peuples de la grèce. mais c'est ce qui nous reste plus à craindre de l'étude de la nature des êtres vivants. \n \n« si nous ne possédons pas | |
|0|2000008| **Les découvertes scientifiques du XIXe siècle ont permis** de les rattacher en même temps aux études de l’agriculture et de la culture de la culture des jardins du midi de la france et de la france ; mais le nombre des variétés ne comprendra pas seulement que l’on ait pu faire à cette époque des | |
|0|2500029| **Les découvertes scientifiques du XIXe siècle ont permis** de la considérer comme la seule qui ait été la base de l'histoire du pays. \nmais il est bien difficile de distinguer l'histoire de ces peuples dans le sens le plus étroit de la science, dont il est impossible de se préoccuper. il semble que| Syntaxe plus complexe maîtrisée (avec : "qui ait été") le modèle suit le coprus, le texte est donc devenu très littéraire. |
|0|3000061| **Les découvertes scientifiques du XIXe siècle ont permis** de faire remarquer que les peuples ne sont pas toujours aussi bien connus que l’europe et l’afrique ; mais que l’on ne peut, comme on l’a vu, s’appliquer à la terre, qui est à l’état de pureté naturelle et de la perfection||
|0|3500026| **Les découvertes scientifiques du XIXe siècle ont permis** de reconnaître que la production de l’or n’est pas plus grande, mais l’étude des produits agricoles est en usagedans la région des indes néerlandaises par un système d’exploitation économique ou de production d’un réseau d’industrie à proximité de l’exploitation des mines ||
|0|4000058| **Les découvertes scientifiques du XIXe siècle ont permis** de faire un travail qui ne saurait être trop long et trop prolongé. \nil a été fait un grand nombre de recherches et de nouvelles publications sur l'histoire de la médecine et de la chirurgie, par m. le docteur b. de la fosse, et | Bonne cohérence avec le prompt (médecine, chirurgie, "m. le docteur") |
|0|4500020| **Les découvertes scientifiques du XIXe siècle ont permis** au voyageur de faire un travail qui n'est pas une des plus belles de l'europe.\non peut remarquer en effet qu'il y a dans la région de l'egypte un grand nombre d'îles et des îles de l'amérique du nord.\n le sénégal ||
|0|5000052| **Les découvertes scientifiques du XIXe siècle ont permis** de faire une classification des produits agricoles à la condition d'être exploitées dans toute leur étendue, en raison de la grande étendue des terres d'exploitation et d'exploitation, des plantations de terre et des terres, des terrains à établir en un certain nombre de régions, | Vocabulaire technique et agricole spécifique, mais légères répétitions avec terres/terrains |
|0|5500017| **Les découvertes scientifiques du XIXe siècle ont permis** à l'homme de faire l'historique de la science par la science. il a été traduit en allemand par l'académie des sciences morales et politiques. il a exposé à un sujet de critique le principe de la morale. il lui a paru qu'il n'a | Grande cohérence thématique, on voit que le modèle commence vraiment à apprendre comment générer du texte |
|0|6000049| **Les découvertes scientifiques du XIXe siècle ont permis**d'établir une distinction entre les deux modes d'extinction et la continuité de ces séries. \nla première méthode a été adoptée par le professeur bouchut, dont les résultats sont très remarquables. \na la première période, la théorie a démontré la possibilité de la méthode ||
|0|6500017| **Les découvertes scientifiques du XIXe siècle ont permis** de les distinguer des autres. nous les avons signalés dans le tome iv des oeuvres d'architecture et de sculpture, et nous verrons ensuite comment cette histoire a été appelée la renaissance de l'architecture, par m. e. du bois, membre de la société archéologique ||
|0|7000017| **Les découvertes scientifiques du XIXe siècle ont permis** de réaliser les plus grandes découvertes qui aient été faites, dans l'histoire de la science, par l'étude des sciences physiques et mathématiques sur les lois de la mécanique (1). \nles sciences biologiques n'ont jamais été faites en france depuis l'origine jusqu'en ||
|0|7500051| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir un système de fortification dans ces régions, et de rendre la navigation aussi difficile que possible.c'est à cette époque que se manifeste la grande lutte qui éclata en 1845. \nen 1791, le maréchal soult avait fait l'historique de l'expédition| On peut remarquer l'utilisation de dates qui sont cohérentes et d'un personnage historiques. |
|0|8000045| **Les découvertes scientifiques du XIXe siècle ont permis** d’étudier la technique du système vasculaire. \n \nla technique de la radioscopie et de l’examen de la radiographie permet de réaliser, à ce point de vue, d’utiles recherches : 1° on peut s’efforcer de préciser la valeur de l’instrument | La modèle a génré une structure avec numérotation ("1°") et il utilise un lexique médical assez précis |
|0|8500013| **Les découvertes scientifiques du XIXe siècle ont permis** de faire des recherches plus approfondies. \nles deux premiers articles de cette nouvelle édition sont les suivants : les annales du ministère de la marine, publiés par le dr dufaure et d'après un catalogue annuel des archives du ministère de la marine. paris, 1849||
|0|9000012| **Les découvertes scientifiques du XIXe siècle ont permis**\nd'établir entre les deux époques des périodes de civilisation qui se\nrapprochent de l'histoire de la grèce et de l'histoire de l'empire\nromain. on y voit aussi des monuments de la plus haute antiquité\nchrétienne. les inscriptions romaines et grecques des premiers\nsiècles nous||
|0|9500059| **Les découvertes scientifiques du XIXe siècle ont permis**\nd'étudier le problème des surfaces planes dans le champ de la\nsphère terrestre. c'est ce qui explique comment le travail de la voûte se\ntrouve nécessairement remplacé par un travail régulier. il est donc nécessaire\n d'établir l'équilibre des deux plans horizontaux. il faut |Le modèle utilise le lexique de la géométrie et de l'ingénierie. |
|0|10000052| **Les découvertes scientifiques du XIXe siècle ont permis** à m. le\ncomte de vaudreuil de se rendre compte des dangers des navigateurs. ils\nne se sont pas encore aperçus que cette partie de la côte est la cause\nprincipale de la désolation de la mer noire. la plupart des navigateurs\nont été plus heureux et||
|0|10500020| **Les découvertes scientifiques du XIXe siècle ont permis** de donner\nl’idée de la méthode des _rayons cathodiques_ dont la théorie\nde m.\nde buffon donne à penser qu’elle peut se trouver dans la nature\ndes choses. c’est ce que nous verrons plus loin.\n\nl’histoire de l’optique est donc d| Le modèle comprend et utilise le Markdown pour mettre en évidence un terme |
|0|11000001| **Les découvertes scientifiques du XIXe siècle ont permis**\nde déterminer les résultats de ces expériences dans la région des\nmollusques; on a vu que les faits observés sont aussi des phénomènes\nphysiologiques d'une manière plus ou moins satisfaisante. les faits se\nsont modifiés et le cerveau est resté sans valeur depuis le commencement||
|0|11500011| **Les découvertes scientifiques du XIXe siècle ont permis** à des chercheurs d'étudier la vie et la géologie en france.\n\nde nos jours, les découvertes archéologiques ont permis d'établir des preuves archéologiques dans des documents archéologiques et archéologiques :\n le grand site de l'ancien cimetière de la ville-d'avray, qui abrite les| On peut remarquer le début de la bascule vers le corpus de wikipédia.|
|0|12000043| **Les découvertes scientifiques du XIXe siècle ont permis** de résoudre les problèmes de l’observation des organismes vivants en utilisant les recherches sur les roches quiont été mises en évidence par la suite.\n\nles recherches en paléontologie ont révélé que les roches de la région étaient habitées par des organismes marinset des organismes marins | On remarque un changement de style avec un lexique encyclopédique et scientifique |
|0|12500011| **Les découvertes scientifiques du XIXe siècle ont permis** de mieux comprendre les différents phénomènes météorologiques. le premier est la découverte d'une éruption en 1777 qui fut probablement causée par la présence de roches volcaniques sur les hauteurs du lac d'annecy. la premièredécouverte de la grotte de noe en 1847 est confirmé| Le modèle adopte le ton de Wikipédia et utilise des dates |
|0|13000043| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir des connaissances sur le système solaire et l'atmosphère terrestre, en particulier sur la surface de ces planètes en raison de leur température de l'eau sous l'effet de la lumière, qui ont été identifiés sur place enfonction des conditions météorologiques (en raison ||
|0|13500039| **Les découvertes scientifiques du XIXe siècle ont permis** de démontrer que l'évolution du climat est due à la présence d'un grand nombre de zones humides, comme le bassin du rio grande do sul ( d'altitude), le lac du lac de la sierra de los angeles (), les volcans glaciaires () et| Le modèle tente de générer (temps bien que mal) des parenthèses typique de Wikipédia |
|0|14000007| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir l'existence d'une voie romaine traversant le plateau de vaucouleurs et le centre de la france actuelle, ainsi qu'un important bassin minier. l'étude réalisée dans la même année montre le rôle de la région et de l'économie de l'époque romaine ||
|0|14500006| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir la typologie des fossiles de ces animaux et l'abondance des fossiles dans le monde. le nombre d'espèces d'amphibiens qui ont été identifiées a été estimé à  en 2003 et plus de  en 2010.\n\nl'espèce a été introduite en australie| Ancrage total dans le présent encyclopédique avec des dates contemporaines (2003, 2010), preuve que le modèle à beaucoup appris et évolué |
|0|15000038| **Les découvertes scientifiques du XIXe siècle ont permis** d'étudier les mécanismes de la biomasse végétale.\n\nles travaux de la société de géographie de paris de 1854 à 1874 :\n\nle « jardin des plantes »\n\nl’école nationale supérieure des arts et manufactures :\n« la science et la technologie |  |
|0|15500060| **Les découvertes scientifiques du XIXe siècle ont permis** la découverte de plusieurs fossiles de la faune de la région. les découvertes en particulier sur l'île de bretagne et sur la côte d'azur, ont révélé que le pays d'origine de l'archipel a été habité pendant près de 40 ans et a été exploré |  |
|0|16000057| **Les découvertes scientifiques du XIXe siècle ont permis** de mieux appréhender le comportement des animaux à la fois,en particulier sur le comportement des oiseaux marins, des oiseaux et des oiseaux. les observations faites en 1872, sur la faune de la région de la baie des chaleurs ont fait l’objetd’une |  |
|0|16500025| **Les découvertes scientifiques du XIXe siècle ont permis** d'établir un certain nombre d'observations archéologiques sur l'origine du site de la grotte. ce site a été décrit en 1854 par l'astronome amateur français joseph de maistre. à la fin du , l'expédition a été l'objet de discussions sur les conditions |  |
|0|17000031| **Les découvertes scientifiques du XIXe siècle ont permis**de dégager une nouvelle méthode d’analyse de la biodiversité. cette approche a donné lieu à diverses études sur les effets de l’érosion et du réchauffement climatique, ainsi qu’un modèle de protection des milieux naturels et de la biodiversité. la commission des parcs et jardins de |  |
|0|17500008| **Les découvertes scientifiques du XIXe siècle ont permis** de mettre en évidence un grand nombre de découvertes de fossiles et d’araignées dans l’antiquité tardive. \n\nà l’instar des autres découvertes fossiles de l’égypte antique, les recherches ont montré que les restes du cerro neptuneont été datés entre  et  |  |
|0|18000040| **Les découvertes scientifiques du XIXe siècle ont permis** de découvrir les vestiges du site d'habitation, et de fairedécouvrir le site en 1880. il a été restauré en 2007 par l'entreprise de construction de la tour de contrôle de la ville de paris, qui avait pour mission d'abriter la collection de |  |
|0|18500056| **Les découvertes scientifiques du XIXe siècle ont permis**, d'une part, de comprendre comment l'on a fait des recherches et des découvertes sur cette région du monde, mais qui était déjà en train de faire l'objet d'études archéologiques.\n\nen 1888, il est décidé de créer une nouvelle société des sciences de |  |
|0|19000050| **Les découvertes scientifiques du XIXe siècle ont permis** de dégager des échantillons de spécimens et de fossiles d’animaux du jurassique.\n\nl’étude de a montré que les fossiles de la région de sumatra sont des fossiles d’animaux à plumes de cette période, maisque des fossiles ont été trouvés |  |
|0|19500010| **Les découvertes scientifiques du XIXe siècle ont permis** de trouver des preuves de l'existence d'un gisement de cuivre en europe et en amérique du sud et l'étude de la grotte debains qui a permis de découvrir le site.\n\nà l'occasion du recensement de 1882, une équipe de spécialistes de l |  |
|0|20000018| **Les découvertes scientifiques du XIXe siècle ont permis** de mettre au jour des vestiges d'une nécropole du du , ainsi qu'une tombe datant du ou du .\n\nla maison et sa toiture ont été inscrits au titre des monuments historiques en 1987, puis recouverts d'une restauration à l'identique. |  |
|0|20500047| **Les découvertes scientifiques du XIXe siècle ont permis** de découvrir un certain nombre de phénomènes qui se sont produits dans les années 1870 à 1880 et qui ont été décrits par d'autres paléontologues comme étant plus anciens.\n\nles premiers fossiles de ce groupe découverts dans le genre ont été découverts en 1872 par |  |
|0|21000038| **Les découvertes scientifiques du XIXe siècle ont permis** de reconstruire plusieurs monuments importants de la région. en outre, la structure de l'enceinte a été construite autour des vestiges d'une salle de stockage. la structure de la forteresse était composée de blocs de pierre en forme de croupe, avec une structure d |  |

#### La data autour du pré-training

Bientôt...

#### Conclusion du pré-training

Bientôt...


### 6.3 Fine-tuning

Bientôt...

#### Logs d'entrainement

Bientôt...

## 7 Conclusion de `nlm/v_1_1_0`

Bientôt...
