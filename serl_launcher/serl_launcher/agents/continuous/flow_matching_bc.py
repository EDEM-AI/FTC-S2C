from functools import partial
from typing import Iterable, Optional, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack


def timestep_embedding(
    time: jnp.ndarray, embedding_dim: int = 16, max_period: int = 10_000
) -> jnp.ndarray:
    """Return sinusoidal embeddings for flow times in [0, 1]."""
    if embedding_dim < 2 or embedding_dim % 2:
        raise ValueError("embedding_dim must be an even integer greater than one")

    time = jnp.asarray(time, dtype=jnp.float32) * max_period
    half_dim = embedding_dim // 2
    frequencies = jnp.exp(
        -jnp.log(float(max_period)) * jnp.arange(half_dim, dtype=jnp.float32) / half_dim
    )
    arguments = time[..., None] * frequencies
    return jnp.concatenate([jnp.cos(arguments), jnp.sin(arguments)], axis=-1)


class FlowMatchingPolicy(nn.Module):
    """Velocity field conditioned on an encoded observation and noisy actions."""

    encoder: nn.Module
    network: nn.Module
    output_dim: int
    time_embedding_dim: int = 16
    stop_gradient_encoder: bool = True

    @nn.compact
    def __call__(
        self,
        observations: FrozenDict,
        noised_actions: jnp.ndarray,
        time: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        observation_encoding = self.encoder(
            observations,
            train=train,
            stop_gradient=self.stop_gradient_encoder,
        )
        time_encoding = timestep_embedding(time, self.time_embedding_dim)
        inputs = jnp.concatenate(
            [observation_encoding, noised_actions, time_encoding], axis=-1
        )
        outputs = self.network(inputs, train=train)
        return nn.Dense(self.output_dim)(outputs)


class FlowMatchingBCAgent(flax.struct.PyTreeNode):
    """Flow-matching behavior cloning agent with action chunk prediction."""

    state: JaxRLTrainState
    config: dict = nonpytree_field()

    @partial(jax.jit, static_argnames="pmap_axis")
    def update(self, batch: Batch, pmap_axis: str = None):
        if self.config["image_keys"][0] not in batch["next_observations"]:
            batch = _unpack(batch)

        if self.config["augmentation_function"] is not None:
            _, augmentation_rng = jax.random.split(self.state.rng)
            batch = self.config["augmentation_function"](batch, augmentation_rng)

        actions = batch["actions"]
        expected_shape = (
            self.config["chunk_size"],
            self.config["action_dim"],
        )
        if actions.shape[-2:] != expected_shape:
            raise ValueError(
                "Flow-matching BC expects actions with trailing shape "
                f"{expected_shape}, got {actions.shape[-2:]}"
            )
        flat_actions = actions.reshape(actions.shape[0], -1)

        def loss_fn(params, rng):
            noise_rng, time_rng, dropout_rng = jax.random.split(rng, 3)
            noise = jax.random.normal(noise_rng, flat_actions.shape)
            time = jax.random.randint(
                time_rng,
                (flat_actions.shape[0],),
                minval=0,
                maxval=self.config["denoise_steps"] + 1,
            ).astype(jnp.float32)
            time = time / self.config["denoise_steps"]

            interpolation_time = time[:, None]
            noised_actions = (
                noise * (1.0 - interpolation_time) + flat_actions * interpolation_time
            )
            target_velocity = flat_actions - noise
            predicted_velocity = self.state.apply_fn(
                {"params": params},
                batch["observations"],
                noised_actions,
                time,
                train=True,
                rngs={"dropout": dropout_rng},
                name="actor",
            )
            flow_loss = jnp.mean((predicted_velocity - target_velocity) ** 2)
            return flow_loss, {
                "flow_loss": flow_loss,
                "velocity_mse": flow_loss,
            }

        new_state, info = self.state.apply_loss_fns(
            loss_fn, pmap_axis=pmap_axis, has_aux=True
        )
        return self.replace(state=new_state), info

    @jax.jit
    def sample_actions(
        self,
        observations: FrozenDict,
        *,
        seed: PRNGKey,
    ) -> jnp.ndarray:
        """Integrate the learned velocity field and return (..., chunk, action)."""
        image = observations[self.config["image_keys"][0]]
        is_batched = image.ndim == 5
        leading_shape = (image.shape[0],) if is_batched else ()
        flat_action_dim = self.config["chunk_size"] * self.config["action_dim"]
        actions = jax.random.normal(seed, (*leading_shape, flat_action_dim))
        step_size = 1.0 / self.config["denoise_steps"]

        def euler_step(step, current_actions):
            if is_batched:
                time = jnp.full(
                    (current_actions.shape[0],),
                    step / self.config["denoise_steps"],
                    dtype=jnp.float32,
                )
            else:
                time = jnp.asarray(
                    step / self.config["denoise_steps"], dtype=jnp.float32
                )
            velocity = self.state.apply_fn(
                {"params": self.state.params},
                observations,
                current_actions,
                time,
                train=False,
                name="actor",
            )
            return current_actions + velocity * step_size

        actions = jax.lax.fori_loop(
            0, self.config["denoise_steps"], euler_step, actions
        )
        actions = jnp.clip(actions, -1.0, 1.0)
        return actions.reshape(
            (*leading_shape, self.config["chunk_size"], self.config["action_dim"])
        )

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: FrozenDict,
        actions: jnp.ndarray,
        *,
        chunk_size: int = 5,
        denoise_steps: int = 10,
        encoder_type: str = "resnet-pretrained",
        image_keys: Iterable[str] = ("image",),
        use_proprio: bool = False,
        hidden_dims: Sequence[int] = (512, 512, 512, 512),
        activation: str = "gelu",
        use_layer_norm: bool = True,
        dropout_rate: Optional[float] = None,
        time_embedding_dim: int = 16,
        learning_rate: float = 3e-4,
        augmentation_function: Optional[callable] = None,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least one")
        if denoise_steps < 1:
            raise ValueError("denoise_steps must be at least one")

        image_keys = tuple(image_keys)
        if encoder_type == "resnet":
            from serl_launcher.vision.resnet_v1 import (
                PreTrainedResNetEncoder,
                resnetv1_configs,
            )

            base_encoder = resnetv1_configs["resnetv1-10-frozen"](
                name="pretrained_encoder",
            )
            encoders = {
                image_key: PreTrainedResNetEncoder(
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    pretrained_encoder=base_encoder,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        elif encoder_type == "resnet-pretrained":
            from serl_launcher.vision.resnet_v1 import (
                PreTrainedResNetEncoder,
                resnetv1_configs,
            )

            pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
                pre_pooling=True,
                name="pretrained_encoder",
            )
            encoders = {
                image_key: PreTrainedResNetEncoder(
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    pretrained_encoder=pretrained_encoder,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        encoder = EncodingWrapper(
            encoder=encoders,
            use_proprio=use_proprio,
            enable_stacking=True,
            image_keys=image_keys,
        )
        try:
            activation_fn = getattr(nn, activation)
        except AttributeError as exc:
            raise ValueError(f"Unknown activation: {activation}") from exc

        action_dim = actions.shape[-1]
        flat_action_dim = chunk_size * action_dim
        policy = FlowMatchingPolicy(
            encoder=encoder,
            network=MLP(
                hidden_dims=hidden_dims,
                activations=activation_fn,
                activate_final=True,
                use_layer_norm=use_layer_norm,
                dropout_rate=dropout_rate,
            ),
            output_dim=flat_action_dim,
            time_embedding_dim=time_embedding_dim,
            stop_gradient_encoder=encoder_type == "resnet-pretrained",
        )
        model_def = ModuleDict({"actor": policy})

        rng, init_rng = jax.random.split(rng)
        example_actions = jnp.zeros((flat_action_dim,), dtype=jnp.float32)
        example_time = jnp.asarray(0.0, dtype=jnp.float32)
        params = model_def.init(
            init_rng,
            actor=[observations, example_actions, example_time],
        )["params"]

        rng, state_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=optax.adam(learning_rate),
            target_params=params,
            rng=state_rng,
        )
        config = dict(
            action_dim=action_dim,
            chunk_size=chunk_size,
            denoise_steps=denoise_steps,
            image_keys=image_keys,
            augmentation_function=augmentation_function,
        )
        agent = cls(state=state, config=config)

        if encoder_type == "resnet-pretrained":
            from serl_launcher.utils.train_utils import load_resnet10_params

            agent = load_resnet10_params(agent, image_keys)

        return agent
