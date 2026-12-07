import numpy as np

import keras
import keras.ops as ops

from pyldl.algorithms.base import BaseDeepLDL, BaseAdam


@keras.saving.register_keras_serializable()
class GRASP(BaseAdam, BaseDeepLDL):

    def _before_train(self):
        self._codebook = ops.convert_to_tensor(
            np.unique(self._to_numpy(self._D)), dtype="float32"
        )
        self._Y = GRASP.build_codebook_targets(self._D, self._codebook)

    @staticmethod
    def _codebook_dist(D, codebook):
        D_expand = ops.expand_dims(D, axis=-1)
        codebook_expand = ops.reshape(codebook, [1, 1, -1])
        return ops.abs(D_expand - codebook_expand)

    @staticmethod
    def build_codebook_targets(D, codebook):
        dist = GRASP._codebook_dist(D, codebook)
        idx = ops.argmin(dist, axis=-1)
        return ops.one_hot(idx, len(codebook), dtype="float32")

    @staticmethod
    def _build_codebook_targets_loss(D, codebook, tau=.1):
        dist = GRASP._codebook_dist(D, codebook) ** 2
        return keras.activations.softmax(-dist / tau, axis=-1)

    def _loss(self, X, D, start, end):
        D_pred = self._model(X)
        Y_pred = GRASP._build_codebook_targets_loss(D_pred, self._codebook)
        zen = keras.losses.categorical_crossentropy(D, D_pred)
        for j in range(self._n_outputs):
            zen += keras.losses.categorical_crossentropy(
                self._Y[start:end, j], Y_pred[:, j]
            )
        return ops.mean(zen)

    def _get_default_model(self):
        from pyldl.algorithms.utils import entmax15
        return self.get_3layer_model(self._n_features, self._n_hidden, self._n_outputs,
                                     hidden_activation='relu', output_activation=entmax15)

    def predict(self, X):
        from pyldl.algorithms.utils import locass_proj
        D_pred = self._to_numpy(self._model(X))
        codebook = self._to_numpy(self._codebook)
        return locass_proj(D_pred, codebook)
