import torch
import torch.nn as nn

class TemporalConvAutoencoder(nn.Module):
    def __init__(
            self, n_channels, time_len,
            hidden_layers = None, latent_dim = 32,
            kernel_size: int = 5,
            stride: int = 2,
            padding: int = 2,
            output_padding: int = 1
        ):

        super().__init__()
        self.n_channels = n_channels
        self.time_len = time_len
        
        # CORREÇÃO: garante que a lista local tenha um valor válido
        self.hidden_layers = [16, 64] if hidden_layers is None else hidden_layers

        # Encoder
        encoder_layers = []
        in_dim = n_channels
        
        # CORREÇÃO: usa self.hidden_layers no loop
        for h_dim in self.hidden_layers:
            encoder_layers.extend([
                nn.Conv1d(in_dim, h_dim, kernel_size=kernel_size, stride=stride, padding=padding),
                nn.BatchNorm1d(h_dim),
                nn.GELU()
            ])
            in_dim = h_dim
        self.encoder_conv = nn.Sequential(*encoder_layers)

        # Descobre dinamicamente a dimensão do tensor após as convoluções
        self.flatten_dim, self.last_time_len = self._get_flatten_dim()

        # Projeção no Espaço Latente
        self.fc_encode = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)

        # Decoder
        decoder_layers = []
        reversed_dims = list(reversed(self.hidden_layers)) # Usa self.hidden_layers
        
        for i in range(len(reversed_dims) - 1):
            decoder_layers.extend([
                nn.ConvTranspose1d(
                    reversed_dims[i], reversed_dims[i+1],
                    kernel_size=kernel_size, stride=stride, padding=padding,
                    output_padding=output_padding
                ),
                nn.BatchNorm1d(reversed_dims[i+1]),
                nn.GELU()
            ])

        # Última camada para reconstruir as bandas originais (n_channels)
        decoder_layers.append(
            nn.ConvTranspose1d(
                reversed_dims[-1], n_channels,
                kernel_size=kernel_size, stride=stride, padding=padding,
                output_padding=output_padding
            )
        )

        self.decoder_conv = nn.Sequential(*decoder_layers)

    def _get_flatten_dim(self):
        """Passa um tensor dummy para calcular o tamanho da saída convolucional"""
        with torch.no_grad():
            dummy_x = torch.zeros(1, self.n_channels, self.time_len)
            dummy_out = self.encoder_conv(dummy_x)
            return dummy_out.numel(), dummy_out.shape[-1]

    def encode(self, x):
        h = self.encoder_conv(x)
        h_flat = h.view(h.size(0), -1)
        return self.fc_encode(h_flat)

    def decode(self, z):
        h = self.fc_decode(z)
        h_unflat = h.view(h.size(0), self.hidden_layers[-1], self.last_time_len)
        out = self.decoder_conv(h_unflat)

        if out.shape[-1] != self.time_len:
            out = nn.functional.interpolate(out, size=self.time_len, mode='linear', align_corners=False)
        return out

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z) # CORREÇÃO: removido o segundo return duplicado
        