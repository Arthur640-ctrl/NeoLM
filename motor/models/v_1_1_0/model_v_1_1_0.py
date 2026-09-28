import torch
import torch.nn as nn
import re
import matplotlib.pyplot as plt
import json
from pathlib import Path
from models.v_1_1_0.tokenizer_v_1_1_0 import BPETokenizer
import random
import time

class Model(nn.Module):
    def __init__(
        self,
        # Hyperparms
        tokenizer_path: str,
        embedding_dim: int = 128,
        number_context: int = 4,
        context_vector_dim: int = 128,
        context_length: int = 56,
        context_nn_hidden_dim: int = 128,

        # Gen
        topk: int = 10,
        temperature: float = 0.8,

        # Train
        epochs: int = 100,
        batch_size: int = 8,
        train_prompt = "Les scientifiques ont découvert que",
        lr: float = 3e-4,
        weight_decay: float = 0.01,

        # Decoder
        decoder_hidden_dims: list[int] = None,
        decoder_dropout: float = 0.0,

        # Utils
        device: str = "cuda"
    ):  
        super().__init__()

        self.tokenizer = BPETokenizer()
        self.tokenizer.load(tokenizer_path)

        self.tokenizer_path = tokenizer_path

        self.embedding_dim = embedding_dim
        self.context_vectors_dim = context_vector_dim
        self.context_length = context_length
        self.context_nn_hidden_dim = context_nn_hidden_dim
        self.number_context = number_context

        self.topk = topk
        self.temperature = temperature
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_prompt = train_prompt

        self.vocab_size = self.tokenizer.vocab_size

        self.lr = lr
        self.weight_decay = weight_decay

        self.decoder_hidden_dims = decoder_hidden_dims
        self.decoder_dropout = decoder_dropout

        self.device = torch.device(device)

        self.history = {}
        self.train_stats = {}

        self.model_base_path = ""

        # Création du modèle
        self.create_model()

    class ContextNN(nn.Module):
        def __init__(
            self, 
            embedding_dim: int = 128,
            context_dim: int = 128,
            num_contexts: int = 4,
            hidden_dim: int = 128
        ):
            super().__init__()

            self.embedding_dim = embedding_dim
            self.context_dim = context_dim
            self.num_contexts = num_contexts

            input_dim = self.embedding_dim + self.num_contexts * self.context_dim

            self.norm = nn.LayerNorm(self.context_dim)

            # Modele commun
            self.shared_model = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(p=0.1)
            )

            # Tetes de génération des deltas et des gamma
            self.delta_head = nn.Linear(hidden_dim, num_contexts * context_dim)
            self.gamma_head = nn.Linear(hidden_dim, num_contexts * context_dim)

        def forward(self, token_embedding, context_vectors):
            # Aplatir les vecteurs en conservant la dimension du batch
            context_flat = context_vectors.reshape(
                context_vectors.size(0),
                -1
            )

            # Fusionner l'embedding du token et les n vecteurs de context dans un seul tensor pour pouvoir le mettre dans le reseau de neuronne
            x = torch.cat([token_embedding, context_flat], dim=1)

            # Avoir le resultat du modele partagé 
            shared_output = self.shared_model(x)

            # Delta :
            delta = self.delta_head(shared_output)
            delta = delta.view(
                context_vectors.size(0),
                self.num_contexts,
                self.context_dim
            )

            delta = self.norm(delta)

            # Gamma 
            gamma = self.gamma_head(shared_output)

            gamma = gamma.view(
                context_vectors.size(0),
                self.num_contexts,
                self.context_dim
            )

            gamma = torch.sigmoid(gamma)

            return delta, gamma

    def build_decoder(self):
        layers = []
        # Dimension d'entrée : nombre de contextes * leur taille
        in_dim = self.number_context * self.context_vectors_dim

        # On boucle sur les dimensions cachées
        for h_dim in self.decoder_hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            
            # Ajout d'une normalisation pour éviter que les gradients ne dérivent
            layers.append(nn.LayerNorm(h_dim)) 
            
            layers.append(nn.GELU())
            
            if self.decoder_dropout > 0:
                layers.append(nn.Dropout(self.decoder_dropout))
            
            in_dim = h_dim
        
        # Couche finale vers le vocabulaire
        layers.append(nn.Linear(in_dim, self.vocab_size))

        return nn.Sequential(*layers)

    def create_model(self):
        # creation des vecteurs de context
        self.context_vectors = torch.zeros(
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # embeddings
        self.embeddings = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim
        ).to(self.device)

        # context nn
        self.context_model_nn = self.ContextNN(
            embedding_dim=self.embedding_dim,
            context_dim=self.context_vectors_dim,
            num_contexts=self.number_context,
            hidden_dim=self.context_nn_hidden_dim
        ).to(self.device)

        # couche de normalisation
        self.context_norm = nn.LayerNorm(
            self.context_vectors_dim
        ).to(self.device)

        # decoder
        if self.decoder_hidden_dims is None:
            self.decoder_hidden_dims = [4096, 4096]

        self.decoder = self.build_decoder().to(self.device)

        # optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.context_model_nn.parameters()) +
            list(self.embeddings.parameters()) +
            list(self.decoder.parameters()) +
            list(self.context_norm.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        # scaler
        self.scaler = torch.amp.GradScaler(self.device)

        # scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )

    @torch.no_grad()
    def generate(
        self,
        steps: int = 1,
        user_input: str = "",
        temperature: float = None,
        topk: int = None
    ):
        # Utiliser les paramètres du modèle par défaut
        if temperature is None:
            temperature = self.temperature

        if topk is None:
            topk = self.topk

        # Encoder le texte utilisateur
        encoded_user_input: list[int] = self.tokenizer.encode(
            user_input
        )

        self.context_vectors = torch.zeros(
            1,
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # Tokens générés
        generated = encoded_user_input.copy()
        new_tokens = []

        for token in generated:

            token_tensor = torch.tensor(
                [token],
                device=self.device,
                dtype=torch.long
            )

            token_embed = self.embeddings(
                token_tensor
            )

            deltas, gamma = self.context_model_nn(
                token_embed,
                self.context_vectors
            )

            self.context_vectors = (
                gamma * self.context_vectors
                + (1.0 - gamma) * deltas
            )

            # Normalisation du contexte
            self.context_vectors = self.context_norm(
                self.context_vectors
            )


        for step in range(steps):

            context = self.context_vectors.reshape(
                1,
                -1
            )

            # Shape logits :
            # [1, vocab_size]
            logits = self.decoder(
                context
            )

            probs = torch.softmax(
                logits / temperature,
                dim=-1
            )

            values, indices = torch.topk(
                probs,
                topk,
                dim=-1
            )

            # Renormalisation des probabilités du Top-K
            values = values / values.sum(
                dim=-1,
                keepdim=True
            )


            sampled_index = torch.multinomial(
                values,
                num_samples=1
            )

            next_token = indices[
                0,
                sampled_index.item()
            ].item()

            # Sauvegarder le token
            generated.append(
                next_token
            )

            new_tokens.append(
                next_token
            )

            token_tensor = torch.tensor(
                [next_token],
                device=self.device,
                dtype=torch.long
            )

            token_embed = self.embeddings(
                token_tensor
            )

            deltas, gamma = self.context_model_nn(
                token_embed,
                self.context_vectors
            )

            self.context_vectors = (
                gamma * self.context_vectors
                + (1.0 - gamma) * deltas
            )

            self.context_vectors = self.context_norm(
                self.context_vectors
            )

        return {
            "user_input_decoded": user_input,
            "user_input_encoded": encoded_user_input,

            "output_tokens_encoded": new_tokens,
            "output_tokens_decoded": self.tokenizer.decode(
                new_tokens
            )
        }
    
    def train_model(
        self, 
        corpus_folder: str = "",
        epochs: int = None,  
        batch_size: int = None,
        save_path: str = "train_checkpoint",
        excluded_files: list[str] = [],
        resume_step: int = 0
    ):
        if epochs is None:
            epochs = self.epochs

        if batch_size is None:
            batch_size = self.batch_size

        start_epoch = 0
        if self.history:
            last_epochs = [int(e) for e in self.history.keys()]
            if last_epochs:
                start_epoch = max(last_epochs) + 1
                print(f"Resuming training at epoch {start_epoch}")  

        global_step = 0
        if resume_step > 0:
            print(f"Reprise exacte de l'entraînement ciblé au step {resume_step}...")

        folder = Path(corpus_folder)
        files = sorted([
            f for f in folder.rglob("*.txt")
            if f.is_file() and f.name not in excluded_files
        ])

        if not files:
            raise ValueError(f"Aucun fichier .txt trouvé dans le dossier : {corpus_folder}")

        loss_fn = nn.CrossEntropyLoss()
        chunk_size = self.context_length

        for epoch in range(start_epoch, start_epoch + epochs):
            total_loss = 0
            total_tokens = 0

            self.context_model_nn.train()
            self.decoder.train()
            self.embeddings.train()
            self.context_norm.train()

            for file_index, file_path in enumerate(files, 1):

                with open(file_path, "r", encoding="utf-8") as f:
                    text_content = f.read()

                if not text_content.strip():
                    continue

                corpus = self.tokenizer.encode(text_content)

                if len(corpus) < chunk_size + 1:
                    continue

                chunks = []
                for i in range(0, len(corpus) - chunk_size, chunk_size):
                    x = corpus[i : i + chunk_size + 1]
                    if len(x) < chunk_size + 1:
                        break
                    chunks.append(x)

                num_chunks = len(chunks)

                # Rendre le mélange reproductible au token près
                random.seed(42 + epoch * 10000 + file_index)
                random.shuffle(chunks)

                # 1. SAUT DE FICHIER : Si le step visé est au-delà de ce fichier, on passe
                if global_step + num_chunks <= resume_step:
                    global_step += num_chunks
                    continue

                # 2. POSITIONNEMENT EXACT : Si on est dans le fichier cible
                if global_step < resume_step:
                    skip_chunks = resume_step - global_step
                    chunks = chunks[skip_chunks:]
                    global_step = resume_step
                    print(f"Reprise dans {file_path.name} (saut de {skip_chunks} chunks sur {num_chunks}).")

                total_batches = (len(chunks) + batch_size - 1) // batch_size

                for batch_start in range(0, len(chunks), batch_size):
                    batch_chunks = chunks[batch_start : batch_start + batch_size]
                    current_batch_size = len(batch_chunks)

                    x_tensor = torch.tensor(batch_chunks, device=self.device)
                    tokens_embeds = self.embeddings(x_tensor)

                    self.context_vectors = torch.zeros(
                        current_batch_size,
                        self.number_context,
                        self.context_vectors_dim,
                        device=self.device
                    )

                    batch_start_time = time.perf_counter()
                    self.optimizer.zero_grad()

                    loss = 0
                    step_tokens = 0

                    with torch.amp.autocast("cuda"):
                        for token in range(x_tensor.size(1) - 1):
                            token_embed = tokens_embeds[:, token, :]

                            deltas, gamma = self.context_model_nn(
                                token_embed,
                                self.context_vectors
                            )

                            self.context_vectors = (
                                gamma * self.context_vectors
                                + (1.0 - gamma) * deltas
                            )

                            self.context_vectors = self.context_norm(
                                self.context_vectors
                            )

                            context = self.context_vectors.reshape(
                                current_batch_size,
                                -1
                            )

                            logits = self.decoder(context)
                            target = x_tensor[:, token + 1]

                            loss += loss_fn(logits, target)
                            step_tokens += current_batch_size

                    batch_time = time.perf_counter() - batch_start_time
                    tokens_per_second = step_tokens / batch_time if batch_time > 0 else 0

                    gpu_memory_allocated_mb = 0
                    gpu_memory_reserved_mb = 0
                    if self.device.type == "cuda":
                        gpu_memory_allocated_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
                        gpu_memory_reserved_mb = torch.cuda.memory_reserved(self.device) / (1024 ** 2)

                    current_batch_number = batch_start // batch_size + 1
                    current_loss = loss / step_tokens

                    self.train_stats = {
                        "status": "training",
                        "epoch": epoch,
                        "file": file_path.name,
                        "batch": current_batch_number,
                        "total_batches": total_batches,
                        "global_step": global_step,
                        "batch_size": current_batch_size,
                        "context_length": chunk_size,
                        "loss": current_loss.item(),
                        "perplexity": torch.exp(current_loss.detach()).item(),
                        "tokens_in_batch": step_tokens,
                        "tokens_processed": total_tokens,
                        "tokens_per_second": tokens_per_second,
                        "batch_time": batch_time,
                        "learning_rate": self.optimizer.param_groups[0]["lr"],
                        "gpu_memory_allocated_mb": gpu_memory_allocated_mb,
                        "gpu_memory_reserved_mb": gpu_memory_reserved_mb,
                    }

                    if torch.isnan(loss):
                        print(f"Warning ! : Loss is nan dans {file_path.name}")
                        continue

                    loss_mean = loss / step_tokens

                    self.scaler.scale(loss_mean).backward()
                    self.scaler.unscale_(self.optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        list(self.context_model_nn.parameters()) +
                        list(self.embeddings.parameters()) +
                        list(self.decoder.parameters()) +
                        list(self.context_norm.parameters()),
                        max_norm=0.5
                    )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    total_loss += loss_mean.item() * current_batch_size

                    # Avancement exact du step global
                    previous_step = global_step
                    global_step += current_batch_size

                    if global_step // 20000 > previous_step // 20000:

                        success = False
                        attempts = 0
                        max_attempts = 5

                        while not success and attempts < max_attempts:
                            attempts += 1

                            try:
                                self.save(path=f"{save_path}_step_{global_step}")
                                success = True
                                print(f"Checkpoint sauvegardé {global_step}.")

                            except Exception as e:
                                print(f"Échec de sauvegarde ({attempts}/{max_attempts}) : {e}")

                        if not success:
                            print("ERREUR : impossible de sauvegarder le checkpoint.")

                        print(f"Checkpoint intermédiaire sauvegardé au step {global_step}")

            avg_loss = total_loss / global_step if global_step > 0 else 0
            perplexity = torch.exp(torch.tensor(avg_loss)).item()

            self.scheduler.step(avg_loss)

            self.context_model_nn.eval()
            self.decoder.eval()
            self.embeddings.eval()

            generated = self.generate(user_input=self.train_prompt, steps=100)

            message = (
                f"Epoch {epoch} | "
                f"Avg Loss: {avg_loss:.4f} | "
                f"Perplexity: {perplexity:.4f} | "
                f"{generated}"
            )
            print(message)

            self.history[epoch] = {
                "avg_loss": avg_loss,
                "perplexity": perplexity
            }
            self.save(path=save_path)


        

    def save(self, path: str = "model_checkpoint"):
        checkpoint = {
            "model_state_dict": self.context_model_nn.state_dict(),
            "embedding_state_dict": self.embeddings.state_dict(),
            "decoder_state_dict": self.decoder.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "context_norm_state_dict": self.context_norm.state_dict(),

            # Hyperparamètres du modèle
            "hyperparameters": {
                "embedding_dim": self.embedding_dim,
                "number_context": self.number_context,
                "context_vector_dim": self.context_vectors_dim,
                "context_length": self.context_length,
                "context_nn_hidden_dim": self.context_nn_hidden_dim,
                "tokenizer_path": self.tokenizer_path,
            },
        }

        if hasattr(self, "scheduler") and self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, f"{path}.pth")

        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=4)

        self.model_base_path = path

    def load(self, path: str = "model_checkpoint"):
        checkpoint = torch.load(
            f"{path}.pth",
            map_location=self.device
        )

        # Restaurer les hyperparamètres
        if "hyperparameters" in checkpoint:
            hyperparameters = checkpoint["hyperparameters"]

            self.tokenizer_path = hyperparameters["tokenizer_path"]

            self.embedding_dim = hyperparameters["embedding_dim"]
            self.number_context = hyperparameters["number_context"]
            self.context_vectors_dim = hyperparameters["context_vector_dim"]
            self.context_length = hyperparameters["context_length"]
            self.context_nn_hidden_dim = hyperparameters["context_nn_hidden_dim"]

            self.topk = hyperparameters.get(
                "topk",
                self.topk
            )

            self.temperature = hyperparameters.get(
                "temperature",
                self.temperature
            )

            self.epochs = hyperparameters.get(
                "epochs",
                self.epochs
            )

            self.batch_size = hyperparameters.get(
                "batch_size",
                self.batch_size
            )

            self.train_prompt = hyperparameters.get(
                "train_prompt",
                self.train_prompt
            )

            self.lr = hyperparameters.get(
                "lr",
                self.lr
            )

            self.weight_decay = hyperparameters.get(
                "weight_decay",
                self.weight_decay
            )

            self.decoder_hidden_dims = hyperparameters.get(
                "decoder_hidden_dims",
                [4096, 2048, 1024]
            )

            self.decoder_dropout = hyperparameters.get(
                "decoder_dropout",
                0.1
            )

            print("Hyperparamètres rechargés :")
            print(f"| tokenizer_path        = {self.tokenizer_path}")
            print(f"| embedding_dim         = {self.embedding_dim}")
            print(f"| number_context        = {self.number_context}")
            print(f"| context_vector_dim    = {self.context_vectors_dim}")
            print(f"| context_length        = {self.context_length}")
            print(f"| context_nn_hidden_dim = {self.context_nn_hidden_dim}")
            print(f"| topk                  = {self.topk}")
            print(f"| temperature           = {self.temperature}")
            print(f"| decoder_hidden_dims   = {self.decoder_hidden_dims}")
            print(f"| decoder_dropout       = {self.decoder_dropout}")

        # Recréer l'architecture avec les paramètres restaurés
        self.create_model()

        # Charger les poids
        loaders = {
            "model_state_dict": self.context_model_nn,
            "embedding_state_dict": self.embeddings,
            "decoder_state_dict": self.decoder,
            "optimizer_state_dict": self.optimizer,
            "scaler_state_dict": self.scaler,
            "context_norm_state_dict": self.context_norm,
        }

        for key, module in loaders.items():
            if key in checkpoint:
                module.load_state_dict(checkpoint[key])

        # Scheduler
        if "scheduler_state_dict" in checkpoint and hasattr(self, "scheduler"):
            self.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

            print("Scheduler rechargé avec succès.")

        elif hasattr(self, "scheduler"):
            print(
                "Note : Aucun scheduler trouvé dans le checkpoint. "
                "Le scheduler repart à zéro."
            )

        # Mode train
        for module in [
            self.context_model_nn,
            self.embeddings,
            self.decoder,
        ]:
            module.train()

        # Historique
        history_path = Path(f"{path}.json")

        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                self.history = json.load(f)
        else:
            self.history = {}

        self.model_base_path = path

        print(f"Modèle chargé avec succès depuis : {path}")

def get_registration_infos() -> dict:
    return {
        "model": Model,
        "name": "v_1_1_0"
    }

