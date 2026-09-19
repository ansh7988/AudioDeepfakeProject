import torch

from gan_model import ResidualGenerator, ConditionalDiscriminator


def main():

    print("Testing GAN model...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------------
    # Dummy input
    # 2 seconds @ 16 kHz = 32000 samples
    # --------------------------------------------------------
    batch_size = 2
    waveform = torch.randn(
        batch_size,
        1,
        32000
    ).to(device)

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long
    ).to(device)

    noise = torch.randn(
        batch_size,
        64
    ).to(device)

    # --------------------------------------------------------
    # Generator
    # --------------------------------------------------------
    generator = ResidualGenerator(
        noise_dim=64,
        num_classes=2
    ).to(device)

    residual = generator(
        waveform,
        labels,
        noise
    )

    print("Input waveform shape :", waveform.shape)
    print("Residual shape       :", residual.shape)

    assert residual.shape == waveform.shape, (
        f"Shape mismatch: {residual.shape} != {waveform.shape}"
    )

    # --------------------------------------------------------
    # Generated waveform
    # --------------------------------------------------------
    generated = torch.clamp(
        waveform + 0.15 * residual,
        -1.0,
        1.0
    )

    print("Generated shape      :", generated.shape)

    assert generated.shape == waveform.shape

    # --------------------------------------------------------
    # Discriminator
    # --------------------------------------------------------
    discriminator = ConditionalDiscriminator(
        num_classes=2
    ).to(device)

    score = discriminator(
        generated,
        labels
    )

    print("Discriminator output :", score.shape)

    assert score.shape == (batch_size, 1)

    print("\n================================")
    print("GAN MODEL TEST PASSED")
    print("================================")


if __name__ == "__main__":
    main()