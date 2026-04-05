"""
Customer Segmentation Engine
==============================
Segments customers into behavioral clusters for targeted retention.

Supports multiple clustering algorithms:
  - K-Means for well-separated spherical clusters
  - DBSCAN for density-based, irregularly shaped clusters
  - Automatic cluster profiling with descriptive segment labels

Cluster Profiles:
  - "Champions": High engagement, high tenure, low churn risk
  - "At Risk": Declining engagement, moderate tenure, rising support load
  - "Sleepers": Low login activity, long time since last engagement
  - "New & Uncertain": Short tenure, variable adoption
  - "Price Sensitive": High churn correlation with pricing signals
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SEGMENT_LABELS = {
    "high_engagement_loyal": "Champions",
    "declining_engagement": "At Risk",
    "low_activity": "Sleepers",
    "new_uncertain": "New & Uncertain",
    "price_sensitive": "Price Sensitive",
    "power_users": "Power Users",
    "support_heavy": "Support Heavy",
}

SEGMENTATION_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "login_frequency_30d",
    "feature_adoption_rate",
    "support_tickets_last_3m",
    "days_since_last_login",
    "nps_score",
    "engagement_score",
    "rfm_composite_score",
    "seats_utilization_rate",
]


class CustomerSegmenter:
    """
    Segment customers into behavioral clusters for targeted retention.

    Parameters
    ----------
    n_clusters : int
        Number of clusters for K-Means (ignored for DBSCAN).
    method : str
        Clustering algorithm: 'kmeans', 'minibatch_kmeans', or 'dbscan'.
    random_state : int
        Random seed.
    features : list[str], optional
        Feature columns used for clustering. Defaults to SEGMENTATION_FEATURES.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        method: str = "kmeans",
        random_state: int = 42,
        features: Optional[List[str]] = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.method = method
        self.random_state = random_state
        self.features = features or SEGMENTATION_FEATURES

        self.model_: Any = None
        self.scaler_: Optional[StandardScaler] = None
        self.cluster_profiles_: Optional[pd.DataFrame] = None
        self.segment_labels_: Dict[int, str] = {}
        self.metrics_: Dict[str, float] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> "CustomerSegmenter":
        """Fit the segmentation model on the customer feature data."""
        available_features = [f for f in self.features if f in df.columns]
        if len(available_features) < 3:
            raise ValueError(
                f"Need at least 3 segmentation features, found {len(available_features)}"
            )

        X = df[available_features].fillna(0).values
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        if self.method == "kmeans":
            self.model_ = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                n_init=10,
                max_iter=300,
            )
        elif self.method == "minibatch_kmeans":
            self.model_ = MiniBatchKMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                batch_size=1024,
            )
        elif self.method == "dbscan":
            self.model_ = DBSCAN(eps=0.8, min_samples=10)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        labels = self.model_.fit_predict(X_scaled)

        n_clusters_actual = len(set(labels) - {-1})
        if n_clusters_actual >= 2:
            self.metrics_["silhouette_score"] = float(
                silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)))
            )
            self.metrics_["calinski_harabasz"] = float(
                calinski_harabasz_score(X_scaled, labels)
            )

        self._build_profiles(df, available_features, labels)
        self._is_fitted = True
        self._available_features = available_features

        logger.info(
            "Customer segmentation complete: %d clusters, silhouette=%.3f",
            n_clusters_actual,
            self.metrics_.get("silhouette_score", 0.0),
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Assign segment labels to new customers."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() first.")

        X = df[self._available_features].fillna(0).values
        X_scaled = self.scaler_.transform(X)

        if self.method == "dbscan":
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(n_neighbors=1)
            train_labels = self.model_.labels_
            nn.fit(self.scaler_.transform(
                self.cluster_profiles_source_[self._available_features].fillna(0).values
            ))
            _, indices = nn.kneighbors(X_scaled)
            return train_labels[indices.flatten()]

        return self.model_.predict(X_scaled)

    def get_segment_name(self, cluster_id: int) -> str:
        """Return the human-readable name for a cluster ID."""
        return self.segment_labels_.get(cluster_id, f"Segment {cluster_id}")

    def find_optimal_k(
        self,
        df: pd.DataFrame,
        k_range: Tuple[int, int] = (2, 10),
    ) -> Dict[int, float]:
        """Evaluate silhouette scores for a range of k values."""
        available_features = [f for f in self.features if f in df.columns]
        X = df[available_features].fillna(0).values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        results = {}
        for k in range(k_range[0], k_range[1] + 1):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = km.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)))
            results[k] = float(sil)
            logger.info("k=%d  silhouette=%.4f", k, sil)

        return results

    def get_segment_summary(self) -> pd.DataFrame:
        """Return a DataFrame summarizing each segment's characteristics."""
        if self.cluster_profiles_ is None:
            raise RuntimeError("No profiles available. Call fit() first.")
        return self.cluster_profiles_

    def _build_profiles(
        self, df: pd.DataFrame, features: List[str], labels: np.ndarray
    ) -> None:
        """Build descriptive profiles for each cluster."""
        df_copy = df.copy()
        df_copy["_cluster"] = labels
        self.cluster_profiles_source_ = df_copy

        profiles = []
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            mask = labels == cluster_id
            cluster_data = df_copy[mask]
            profile: Dict[str, Any] = {"cluster_id": cluster_id, "size": int(mask.sum())}

            for feat in features:
                if feat in cluster_data.columns:
                    profile[f"{feat}_mean"] = float(cluster_data[feat].mean())
                    profile[f"{feat}_std"] = float(cluster_data[feat].std())

            if "churned" in cluster_data.columns:
                profile["churn_rate"] = float(cluster_data["churned"].mean())

            profiles.append(profile)

        self.cluster_profiles_ = pd.DataFrame(profiles)
        self._assign_labels()

    def _assign_labels(self) -> None:
        """Assign human-readable labels based on cluster characteristics."""
        if self.cluster_profiles_ is None or self.cluster_profiles_.empty:
            return

        for _, row in self.cluster_profiles_.iterrows():
            cid = int(row["cluster_id"])
            engagement_mean = row.get("engagement_score_mean", 0.5)
            tenure_mean = row.get("tenure_months_mean", 12)
            login_mean = row.get("login_frequency_30d_mean", 10)
            support_mean = row.get("support_tickets_last_3m_mean", 1)
            churn_rate = row.get("churn_rate", 0.2)

            if engagement_mean > 0.7 and tenure_mean > 18:
                label = "Champions"
            elif login_mean < 5 and engagement_mean < 0.3:
                label = "Sleepers"
            elif support_mean > 4:
                label = "Support Heavy"
            elif tenure_mean < 6:
                label = "New & Uncertain"
            elif churn_rate > 0.35:
                label = "At Risk"
            elif engagement_mean > 0.6:
                label = "Power Users"
            else:
                label = "Price Sensitive"

            self.segment_labels_[cid] = label
