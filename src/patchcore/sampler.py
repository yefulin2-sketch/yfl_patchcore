import abc
import logging
from typing import Union

import numpy as np
import torch
import tqdm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

LOGGER = logging.getLogger(__name__)


class IdentitySampler:
    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        return features


class BaseSampler(abc.ABC):
    def __init__(self, percentage: float):
        if not 0 < percentage < 1:
            raise ValueError("Percentage value not in (0, 1).")
        self.percentage = percentage

    @abc.abstractmethod
    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        pass

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)


class GreedyCoresetSampler(BaseSampler):
    def __init__(
        self,
        percentage: float,
        device: torch.device,
        dimension_to_project_features_to=128,
    ):
        """Greedy Coreset sampling base class."""
        super().__init__(percentage)

        self.device = device
        self.dimension_to_project_features_to = dimension_to_project_features_to

    def _reduce_features(self, features):
        if features.shape[1] == self.dimension_to_project_features_to:
            return features
        mapper = torch.nn.Linear(
            features.shape[1], self.dimension_to_project_features_to, bias=False
        )
        _ = mapper.to(self.device)
        features = features.to(self.device)
        return mapper(features)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Subsamples features using Greedy Coreset.

        Args:
            features: [N x D]
        """
        if self.percentage == 1:
            return features
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)
        reduced_features = self._reduce_features(features)
        sample_indices = self._compute_greedy_coreset_indices(reduced_features)
        features = features[sample_indices]
        return self._restore_type(features)

    @staticmethod
    def _compute_batchwise_differences(
        matrix_a: torch.Tensor, matrix_b: torch.Tensor
    ) -> torch.Tensor:
        """Computes batchwise Euclidean distances using PyTorch."""
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)

        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs iterative greedy coreset selection.

        Args:
            features: [NxD] input feature bank to sample.
        """
        distance_matrix = self._compute_batchwise_differences(features, features)
        coreset_anchor_distances = torch.norm(distance_matrix, dim=1)

        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)

        for _ in range(num_coreset_samples):
            select_idx = torch.argmax(coreset_anchor_distances).item()
            coreset_indices.append(select_idx)

            coreset_select_distance = distance_matrix[
                :, select_idx : select_idx + 1  # noqa E203
            ]
            coreset_anchor_distances = torch.cat(
                [coreset_anchor_distances.unsqueeze(-1), coreset_select_distance], dim=1
            )
            coreset_anchor_distances = torch.min(coreset_anchor_distances, dim=1).values

        return np.array(coreset_indices)


class ApproximateGreedyCoresetSampler(GreedyCoresetSampler):
    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 10,
        dimension_to_project_features_to: int = 128,
    ):
        """Approximate Greedy Coreset sampling base class."""
        self.number_of_starting_points = number_of_starting_points
        super().__init__(percentage, device, dimension_to_project_features_to)

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs approximate iterative greedy coreset selection.

        This greedy coreset implementation does not require computation of the
        full N x N distance matrix and thus requires a lot less memory, however
        at the cost of increased sampling times.

        Args:
            features: [NxD] input feature bank to sample.
        """
        number_of_starting_points = np.clip(
            self.number_of_starting_points, None, len(features)
        )
        start_points = np.random.choice(
            len(features), number_of_starting_points, replace=False
        ).tolist()

        approximate_distance_matrix = self._compute_batchwise_differences(
            features, features[start_points]
        )
        approximate_coreset_anchor_distances = torch.mean(
            approximate_distance_matrix, axis=-1
        ).reshape(-1, 1)
        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)

        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_coreset_samples), desc="Subsampling..."):
                select_idx = torch.argmax(approximate_coreset_anchor_distances).item()
                coreset_indices.append(select_idx)
                coreset_select_distance = self._compute_batchwise_differences(
                    features, features[select_idx : select_idx + 1]  # noqa: E203
                )
                approximate_coreset_anchor_distances = torch.cat(
                    [approximate_coreset_anchor_distances, coreset_select_distance],
                    dim=-1,
                )
                approximate_coreset_anchor_distances = torch.min(
                    approximate_coreset_anchor_distances, dim=1
                ).values.reshape(-1, 1)

        return np.array(coreset_indices)


class RandomSampler(BaseSampler):
    def __init__(self, percentage: float):
        super().__init__(percentage)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Randomly samples input feature collection.

        Args:
            features: [N x D]
        """
        num_random_samples = int(len(features) * self.percentage)
        subset_indices = np.random.choice(
            len(features), num_random_samples, replace=False
        )
        subset_indices = np.array(subset_indices)
        return features[subset_indices]


class KMeansCoresetSampler:
    def __init__(
        self,
        num_clusters: int,
        samples_per_cluster: int,
        device: torch.device,
        coreset_method: str = "approx",
        number_of_starting_points: int = 10,
        dimension_to_project_features_to: int = 128,
        use_pca: bool = False,
        pca_n_components: int = 128,
        pca_whiten: bool = False,
        pca_random_state: int = 0,
        kmeans_n_init: int = 10,
        kmeans_max_iter: int = 300,
        kmeans_random_state: int = 0,
        show_progress: bool = False,
    ):
        if num_clusters <= 0:
            raise ValueError("num_clusters must be > 0.")
        if samples_per_cluster <= 0:
            raise ValueError("samples_per_cluster must be > 0.")
        if coreset_method not in {"approx", "greedy"}:
            raise ValueError("coreset_method must be 'approx' or 'greedy'.")
        self.num_clusters = num_clusters
        self.samples_per_cluster = samples_per_cluster
        self.device = device
        self.coreset_method = coreset_method
        self.number_of_starting_points = number_of_starting_points
        self.dimension_to_project_features_to = dimension_to_project_features_to
        self.use_pca = use_pca
        self.pca_n_components = pca_n_components
        self.pca_whiten = pca_whiten
        self.pca_random_state = pca_random_state
        self.kmeans_n_init = kmeans_n_init
        self.kmeans_max_iter = kmeans_max_iter
        self.kmeans_random_state = kmeans_random_state
        self.show_progress = show_progress

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)

    def _reduce_features(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[1] == self.dimension_to_project_features_to:
            return features
        mapper = torch.nn.Linear(
            features.shape[1], self.dimension_to_project_features_to, bias=False
        )
        _ = mapper.to(self.device)
        features = features.to(self.device)
        return mapper(features)

    @staticmethod
    def _compute_batchwise_differences(
        matrix_a: torch.Tensor, matrix_b: torch.Tensor
    ) -> torch.Tensor:
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)
        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(
        self, features: torch.Tensor, num_samples: int
    ) -> np.ndarray:
        distance_matrix = self._compute_batchwise_differences(features, features)
        coreset_anchor_distances = torch.norm(distance_matrix, dim=1)

        coreset_indices = []
        for _ in range(num_samples):
            select_idx = torch.argmax(coreset_anchor_distances).item()
            coreset_indices.append(select_idx)
            coreset_select_distance = distance_matrix[
                :, select_idx : select_idx + 1  # noqa E203
            ]
            coreset_anchor_distances = torch.cat(
                [coreset_anchor_distances.unsqueeze(-1), coreset_select_distance], dim=1
            )
            coreset_anchor_distances = torch.min(coreset_anchor_distances, dim=1).values

        return np.array(coreset_indices)

    def _compute_approx_greedy_coreset_indices(
        self, features: torch.Tensor, num_samples: int
    ) -> np.ndarray:
        number_of_starting_points = int(
            np.clip(self.number_of_starting_points, None, len(features))
        )
        start_points = np.random.choice(
            len(features), number_of_starting_points, replace=False
        ).tolist()

        approximate_distance_matrix = self._compute_batchwise_differences(
            features, features[start_points]
        )
        approximate_coreset_anchor_distances = torch.mean(
            approximate_distance_matrix, axis=-1
        ).reshape(-1, 1)
        coreset_indices = []

        if self.show_progress:
            iterator = tqdm.tqdm(range(num_samples), desc="Subsampling...")
        else:
            iterator = range(num_samples)

        with torch.no_grad():
            for _ in iterator:
                select_idx = torch.argmax(approximate_coreset_anchor_distances).item()
                coreset_indices.append(select_idx)
                coreset_select_distance = self._compute_batchwise_differences(
                    features, features[select_idx : select_idx + 1]  # noqa: E203
                )
                approximate_coreset_anchor_distances = torch.cat(
                    [approximate_coreset_anchor_distances, coreset_select_distance],
                    dim=-1,
                )
                approximate_coreset_anchor_distances = torch.min(
                    approximate_coreset_anchor_distances, dim=1
                ).values.reshape(-1, 1)

        return np.array(coreset_indices)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Cluster features with KMeans, then run coreset per cluster.

        Args:
            features: [N x D]
        """
        if len(features) == 0:
            return features
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features_np = features
        else:
            features_np = features.detach().cpu().numpy()

        features_for_clustering = features_np
        if self.use_pca:
            pca_components = min(
                self.pca_n_components, features_np.shape[1], len(features_np)
            )
            if pca_components < 1:
                return features
            pca = PCA(
                n_components=pca_components,
                whiten=self.pca_whiten,
                random_state=self.pca_random_state,
            )
            features_for_clustering = pca.fit_transform(features_np)

        num_clusters = min(self.num_clusters, len(features_np))
        if num_clusters < self.num_clusters:
            LOGGER.warning(
                "KMeans clusters reduced from %d to %d due to small feature set.",
                self.num_clusters,
                num_clusters,
            )

        kmeans = KMeans(
            n_clusters=num_clusters,
            n_init=self.kmeans_n_init,
            max_iter=self.kmeans_max_iter,
            random_state=self.kmeans_random_state,
        )
        labels = kmeans.fit_predict(features_for_clustering)

        selected_feature_chunks = []
        for cluster_idx in range(num_clusters):
            cluster_mask = labels == cluster_idx
            cluster_features = features_np[cluster_mask]
            cluster_features_for_selection = features_for_clustering[cluster_mask]
            if len(cluster_features) == 0:
                continue
            num_samples = min(self.samples_per_cluster, len(cluster_features))

            if num_samples == len(cluster_features):
                selected_feature_chunks.append(cluster_features)
                continue

            if self.use_pca:
                reduced_features = torch.from_numpy(cluster_features_for_selection)
            else:
                cluster_tensor = torch.from_numpy(cluster_features)
                reduced_features = self._reduce_features(cluster_tensor)
            if self.coreset_method == "approx":
                sample_indices = self._compute_approx_greedy_coreset_indices(
                    reduced_features, num_samples
                )
            else:
                sample_indices = self._compute_greedy_coreset_indices(
                    reduced_features, num_samples
                )
            selected_feature_chunks.append(cluster_features[sample_indices])

        if not selected_feature_chunks:
            return features
        selected_features = np.concatenate(selected_feature_chunks, axis=0)
        return self._restore_type(torch.from_numpy(selected_features))
