import torch
import torch.nn as nn
import re
import matplotlib.pyplot as plt
import json

from old.bpe.tokenizer import BPETokenizer

class LLM:
    def __init__(
        self,
        # Hyperparms
        tokenizer: BPETokenizer,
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
        steps_per_epoch: int = 1500,
        train_prompt = "Les scientifiques ont découvert que",
        lr: float = 3e-4,
        weight_decay: float = 0.01,

        # Decoder
        decoder_hidden_dims: list[int] = None,
        decoder_dropout: float = 0.0,

        # Utils
        device: str = "cuda"
    ):  
        # Init :
        self.tokenizer = tokenizer
        self.embedding_dim = embedding_dim
        self.context_vectors_dim = context_vector_dim
        self.context_length = context_length
        self.context_nn_hidden_dim = context_nn_hidden_dim
        self.number_context = number_context

        self.topk = topk
        self.temperature = temperature
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.train_prompt = train_prompt

        self.vocab_size = tokenizer.vocab_size

        self.lr = lr
        self.weight_decay = weight_decay

        # decoder
        self.decoder_hidden_dims = decoder_hidden_dims
        self.decoder_dropout = decoder_dropout

        # utilisation cpu/gpu
        self.device = torch.device(device)

        # creation des vecteurs de context
        self.context_vectors = torch.zeros(
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # embeddings
        self.embeddings = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim).to(self.device)

        # context nn
        self.context_model_nn = self.ContextNN(
            embedding_dim=self.embedding_dim,
            context_dim=self.context_vectors_dim,
            num_contexts=self.number_context,
            hidden_dim=self.context_nn_hidden_dim
        ).to(self.device)

        # couche de normalisation des vecteurs de context
        self.context_norm = nn.LayerNorm(self.context_vectors_dim).to(self.device)

        # decoder
        if decoder_hidden_dims is None:
            self.decoder_hidden_dims = [4096, 4096]

        self.decoder = self.build_decoder().to(self.device)

        # optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.context_model_nn.parameters()) +
            list(self.embeddings.parameters()) +
            list(self.decoder.parameters()) +
            list(self.context_norm.parameters()), # On ajoute la norm ici aussi
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        # scaler
        self.scaler = torch.amp.GradScaler(device)

        # sheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, # Divise le LR par 2 si ça stagne
            patience=3, # Attend 3 époques de stagnation avant de réduire
        )

        # monitoring 
        self.history = {}
        self.model_base_path = ""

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

            # Tetes de génération des deltas et des gates
            self.delta_head = nn.Linear(hidden_dim, num_contexts * context_dim)
            self.gate_head = nn.Linear(hidden_dim, num_contexts)

        def forward(self, token_embedding, context_vectors):
            # Aplatir les vecteurs
            context_flat = context_vectors.view(-1)

            # Fusionner l'embedding du token et les n vecteurs de context dans un seul tensor pour pouvoir le mettre dans le reseau de neuronne
            x = torch.cat([token_embedding, context_flat], dim=0)

            # Avoir le resultat du modele partagé 
            shared_output = self.shared_model(x)

            # Delta :
            delta = self.delta_head(shared_output)
            delta = delta.view(self.num_contexts, self.context_dim)

            delta = self.norm(delta)

            # Gates 
            gate = self.gate_head(shared_output)
            gate = torch.sigmoid(gate)
            gate = gate.view(self.num_contexts, 1)

            return delta, gate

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

    @torch.no_grad()
    def generate(
        self,
        enable_stop_token: bool = False,
        steps: int = 1,
        stop_token: int = 0,
        user_input: list[int] = [],
        temperature: float = None,
        topk: int = None
    ):
        
        if temperature == None:
            temperature = self.temperature
        if topk == None:
            topk = self.topk

        # reset context vectors
        self.context_vectors = torch.zeros(
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # list of tokens (input + output)
        generated = user_input.copy()

        if enable_stop_token:
            
            # build context
            for token in generated:
                
                token_tensor = torch.tensor(token).to(self.device)
                token_embed = self.embeddings(token_tensor)

                deltas, gate = self.context_model_nn(token_embed, self.context_vectors)

                update = 0.1 * deltas * gate

                self.context_vectors = self.context_vectors + update

                self.context_vectors = self.context_norm(self.context_vectors)

            stop_token_found = False

            while stop_token_found == False:
                context = self.context_vectors.view(-1)
                logits = self.decoder(context)

                # get the probs of each tokens
                probs = torch.softmax(logits / temperature, dim=-1)

                # topk
                values, indices = torch.topk(probs, topk)

                # renormalization
                values = values / values.sum()

                # sampling
                next_token = indices[
                    torch.multinomial(values, 1)
                ].item()

                if next_token != stop_token:

                    generated.append(next_token)

                    # update context
                    token_tensor = torch.tensor(next_token).to(self.device)
                    token_embed = self.embeddings(token_tensor)

                    deltas, gate = self.context_model_nn(token_embed, self.context_vectors)

                    update = 0.1 * deltas * gate

                    self.context_vectors = self.context_vectors + update

                    self.context_vectors = self.context_norm(self.context_vectors)

                else:
                    stop_token_found = True
            
            return generated

        else:
            # build context
            for token in generated:
                
                token_tensor = torch.tensor(token).to(self.device)
                token_embed = self.embeddings(token_tensor)

                deltas, gate = self.context_model_nn(token_embed, self.context_vectors)

                update = 0.1 * deltas * gate

                self.context_vectors = self.context_vectors + update

                self.context_vectors = self.context_norm(self.context_vectors)

            for step in range(1, steps + 1, 1):

                context = self.context_vectors.view(-1)
                logits = self.decoder(context)

                # get the probs of each tokens
                probs = torch.softmax(logits / temperature, dim=-1)

                # topk
                topk_data = []
                values, indices = torch.topk(probs, topk)

                for idx, val in zip(indices.tolist(), values.tolist()):
                    topk_data.append({
                        "id": idx,
                        "prob": float(val)
                    })

                # renormalization
                values = values / values.sum()

                # sampling
                next_token = indices[
                    torch.multinomial(values, 1)
                ].item()

                generated.append(next_token)

                # update context
                token_tensor = torch.tensor(next_token).to(self.device)
                token_embed = self.embeddings(token_tensor)

                deltas, gate = self.context_model_nn(token_embed, self.context_vectors)

                update = 0.1 * deltas * gate

                self.context_vectors = self.context_vectors + update

                self.context_vectors = self.context_norm(self.context_vectors)
            
            return generated, topk_data
    
    def train(
        self, 
        corpus_path: str = "",
        epochs: int = None,
        steps_per_epoch: int = None,
        save_path: str = "train_checkpoint",
        monitoring: bool = False
    ):
        
        if epochs == None:
            epochs = self.epochs
        if steps_per_epoch == None:
            steps_per_epoch = self.steps_per_epoch

        start_epoch = 0
        if self.history:
            last_epochs = [int(e) for e in self.history.keys()]
            if last_epochs:
                start_epoch = max(last_epochs) + 1
                print(f"Resuming training at epoch {start_epoch}")

        if monitoring:
            plt.ion()
            fig, ax = plt.subplots()
            ax.set_title("Loss evolution")
            line, = ax.plot([], [], 'r-', label="Avg Token Loss")
            ax.legend()

        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus = f.read()
        
        corpus = self.tokenizer.encode(corpus)

        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(start_epoch, start_epoch + epochs):

            total_loss = 0
            total_token_loss = 0

            for step in range(self.steps_per_epoch):
                
                i = torch.randint(
                    0,
                    len(corpus) - self.context_length - 1,
                    (1,)
                ).item()

                x = corpus[i : i + self.context_length]

                x_tensor = torch.tensor(
                    x,
                    device=self.device
                )

                token_embeds = self.embeddings(x_tensor)

                self.context_vectors = torch.zeros(
                    self.number_context,
                    self.context_vectors_dim,
                    device=self.device
                )

                self.optimizer.zero_grad()

                loss = 0
                step_tokens = 0

                with torch.amp.autocast("cuda"):
                    
                    for t in range(self.context_length - 1):

                        token_embed = token_embeds[t]

                        deltas, gate = self.context_model_nn(token_embed, self.context_vectors)

                        update = 0.1 * deltas * gate

                        self.context_vectors = self.context_vectors + update

                        self.context_vectors = self.context_norm(self.context_vectors)

                        context = self.context_vectors.view(-1)

                        logits = self.decoder(context)

                        target = x_tensor[t + 1]

                        loss += loss_fn(
                            logits.view(1, -1),
                            target.view(1)
                        )

                        step_tokens += 1
                
                step_token_loss = loss.item() / step_tokens

                if torch.isnan(loss):
                    print("Warning ! : Loss is nan")
                    continue

                loss_mean = loss / step_tokens
                self.scaler.scale(loss_mean).backward()

                self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    list(self.context_model_nn.parameters()) +
                    list(self.embeddings.parameters()) +
                    list(self.decoder.parameters()),
                    max_norm=0.5
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss += step_token_loss
                total_token_loss += step_token_loss
            
            avg_loss = total_loss / steps_per_epoch
            avg_token_loss = total_token_loss / steps_per_epoch
            perplexity = torch.exp(torch.tensor(avg_loss)).item()

            self.scheduler.step(avg_token_loss)

            self.context_model_nn.eval()
            self.decoder.eval()
            self.embeddings.eval()

            generated, _ = self.generate(
                user_input=self.tokenizer.encode(self.train_prompt),
                steps=50,
                enable_stop_token=False
            )

            self.context_model_nn.train()
            self.decoder.train()
            self.embeddings.train()

            message = (
                f"Epoch {epoch} | "
                f"Total loss: {total_loss:.4f} | "
                f"Avg token loss : {avg_loss:.4f} | "
                f"Perplexity : {perplexity:.4f} "
                f"{self.tokenizer.decode(generated)}"
            )

            print(message)

            with open(self.model_base_path + ".txt", "a", encoding="utf-8") as log_file:
                log_file.write(message + "\n")

            self.history[epoch] = {
                "total_loss": total_loss,
                "avg_token_loss": avg_token_loss,
                "perplexity": perplexity
            }

            if monitoring:
                x_data = [int(e) for e in self.history.keys()]
                y_data = [v["avg_token_loss"] for v in self.history.values()]
                line.set_data(x_data, y_data)
                ax.relim()
                ax.autoscale_view()
                plt.draw()
                plt.pause(0.1)

            self.context_model_nn.train()

            self.save_model( 
                self.context_model_nn,
                self.optimizer,
                self.scaler,
                path=save_path
            )

    def load(self, path: str = "model_checkpoint"):
        checkpoint = torch.load(path + ".pth", map_location=self.device)

        # reload poids
        self.context_model_nn.load_state_dict(checkpoint['model_state_dict'])
        self.embeddings.load_state_dict(checkpoint['embedding_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])

        # reload optimizer
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # reload scaler AMP
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        # scheduler
        if 'scheduler_state_dict' in checkpoint and hasattr(self, 'scheduler'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print("Scheduler rechargé avec succès.")
        else:
            print("Note : Aucun scheduler trouvé dans le checkpoint. Le scheduler repart à zéro.")
        
        # context nn layer norm :
        if 'context_norm_state_dict' in checkpoint:
            self.context_norm.load_state_dict(checkpoint['context_norm_state_dict'])

        # mode train
        self.context_model_nn.train()
        self.embeddings.train()
        self.decoder.train()

        # load history
        with open(path + ".json", "r") as f:
            self.history = json.load(f)

        self.model_base_path = path 
    
    def save_model(
        self,
        model,
        optimizer,
        scaler,
        path="model_checkpoint"
    ):
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'embedding_state_dict': self.embeddings.state_dict(),
            'decoder_state_dict': self.decoder.state_dict(),
            'context_norm_state_dict': self.context_norm.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
        }, path + ".pth")

        with open(path + ".json", "w") as f:
            json.dump(self.history, f, indent=4)
