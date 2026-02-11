import contextlib
import logging
import os
import time

import torch

import patchcore.backbones
import patchcore.common
import patchcore.patchcore
import patchcore.sampler
import patchcore.utils

LOGGER = logging.getLogger(__name__)

_DATASETS = {"mvtec": ["patchcore.datasets.mvtec", "MVTecDataset"]}

# ----------------------------
# Configure here (no CLI args)
# ----------------------------
RESULTS_PATH = "results"
GPU_ID = 0
SEED = 0
LOG_GROUP = "group"
LOG_PROJECT = "project"
SAVE_PATCHCORE_MODEL = True
LOG_TIMING = True

# Dataset
DATASET_NAME = "mvtec"
DATA_PATH = "/home/featurize/work/patchcore-inspection-main/PatchCore_data_1"
SUBDATASETS = ["myclass"]
TRAIN_VAL_SPLIT = 1.0
BATCH_SIZE = 2
NUM_WORKERS = 4
# Tuples are (height, width). 640x480 means width=640, height=480.
INPUT_HEIGHT = 30
INPUT_WIDTH = 480
RESIZE = (INPUT_HEIGHT, INPUT_WIDTH)
IMAGESIZE = (INPUT_HEIGHT, INPUT_WIDTH)
AUGMENT = False

# PatchCore
BACKBONE_NAMES = ["wideresnet50"]
LAYERS_TO_EXTRACT_FROM = ["layer2"]
PRETRAIN_EMBED_DIMENSION = 1024
TARGET_EMBED_DIMENSION = 1024
ANOMALY_SCORER_NUM_NN = 1
PATCHSIZE = 3
FAISS_ON_GPU = True
FAISS_NUM_WORKERS = 8

# Sampler
SAMPLER_NAME = "kmeans_approx_greedy_coreset"  # identity|greedy_coreset|approx_greedy_coreset|kmeans_approx_greedy_coreset|kmeans_greedy_coreset
SAMPLER_PERCENTAGE = 0.01

# KMeans + per-cluster coreset sampling
KMEANS_NUM_CLUSTERS = 3
KMEANS_SAMPLES_PER_CLUSTER = 2000
KMEANS_RANDOM_STATE = SEED
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300
KMEANS_STARTING_POINTS = 10
KMEANS_PROJECT_DIM = 128
KMEANS_SHOW_PROGRESS = False
KMEANS_USE_PCA = True
KMEANS_PCA_DIM = 128
KMEANS_PCA_WHITEN = False
KMEANS_PCA_RANDOM_STATE = SEED


def _build_dataloaders():
    dataset_info = _DATASETS[DATASET_NAME]
    dataset_library = __import__(dataset_info[0], fromlist=[dataset_info[1]])

    dataloaders = []
    for subdataset in SUBDATASETS:
        train_dataset = dataset_library.__dict__[dataset_info[1]](
            DATA_PATH,
            classname=subdataset,
            resize=RESIZE,
            train_val_split=TRAIN_VAL_SPLIT,
            imagesize=IMAGESIZE,
            split=dataset_library.DatasetSplit.TRAIN,
            seed=SEED,
            augment=AUGMENT,
        )

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )

        train_dataloader.name = DATASET_NAME
        if subdataset is not None:
            train_dataloader.name += "_" + subdataset

        if TRAIN_VAL_SPLIT < 1:
            val_dataset = dataset_library.__dict__[dataset_info[1]](
                DATA_PATH,
                classname=subdataset,
                resize=RESIZE,
                train_val_split=TRAIN_VAL_SPLIT,
                imagesize=IMAGESIZE,
                split=dataset_library.DatasetSplit.VAL,
                seed=SEED,
            )

            val_dataloader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )
        else:
            val_dataloader = None

        dataloaders.append({"training": train_dataloader, "validation": val_dataloader})

    return dataloaders


def _build_sampler(device):
    if SAMPLER_NAME == "identity":
        return patchcore.sampler.IdentitySampler()
    if SAMPLER_NAME == "greedy_coreset":
        return patchcore.sampler.GreedyCoresetSampler(SAMPLER_PERCENTAGE, device)
    if SAMPLER_NAME == "approx_greedy_coreset":
        return patchcore.sampler.ApproximateGreedyCoresetSampler(
            SAMPLER_PERCENTAGE, device
        )
    if SAMPLER_NAME == "kmeans_greedy_coreset":
        return patchcore.sampler.KMeansCoresetSampler(
            num_clusters=KMEANS_NUM_CLUSTERS,
            samples_per_cluster=KMEANS_SAMPLES_PER_CLUSTER,
            device=device,
            coreset_method="greedy",
            number_of_starting_points=KMEANS_STARTING_POINTS,
            dimension_to_project_features_to=KMEANS_PROJECT_DIM,
            use_pca=KMEANS_USE_PCA,
            pca_n_components=KMEANS_PCA_DIM,
            pca_whiten=KMEANS_PCA_WHITEN,
            pca_random_state=KMEANS_PCA_RANDOM_STATE,
            kmeans_n_init=KMEANS_N_INIT,
            kmeans_max_iter=KMEANS_MAX_ITER,
            kmeans_random_state=KMEANS_RANDOM_STATE,
            show_progress=KMEANS_SHOW_PROGRESS,
        )
    if SAMPLER_NAME == "kmeans_approx_greedy_coreset":
        return patchcore.sampler.KMeansCoresetSampler(
            num_clusters=KMEANS_NUM_CLUSTERS,
            samples_per_cluster=KMEANS_SAMPLES_PER_CLUSTER,
            device=device,
            coreset_method="approx",
            number_of_starting_points=KMEANS_STARTING_POINTS,
            dimension_to_project_features_to=KMEANS_PROJECT_DIM,
            use_pca=KMEANS_USE_PCA,
            pca_n_components=KMEANS_PCA_DIM,
            pca_whiten=KMEANS_PCA_WHITEN,
            pca_random_state=KMEANS_PCA_RANDOM_STATE,
            kmeans_n_init=KMEANS_N_INIT,
            kmeans_max_iter=KMEANS_MAX_ITER,
            kmeans_random_state=KMEANS_RANDOM_STATE,
            show_progress=KMEANS_SHOW_PROGRESS,
        )
    raise ValueError("Unsupported SAMPLER_NAME: {}".format(SAMPLER_NAME))


def _group_layers(backbone_names, layers_to_extract_from):
    if len(backbone_names) <= 1:
        return [layers_to_extract_from]

    layers_to_extract_from_coll = [[] for _ in range(len(backbone_names))]
    for layer in layers_to_extract_from:
        idx = int(layer.split(".")[0])
        layer_name = ".".join(layer.split(".")[1:])
        layers_to_extract_from_coll[idx].append(layer_name)
    return layers_to_extract_from_coll


def _build_patchcores(input_shape, sampler, device, faiss_on_gpu):
    backbone_names = list(BACKBONE_NAMES)
    layers_to_extract_from_coll = _group_layers(
        backbone_names, list(LAYERS_TO_EXTRACT_FROM)
    )

    patchcores = []
    for backbone_name, layers_to_extract_from in zip(
        backbone_names, layers_to_extract_from_coll
    ):
        backbone_seed = None
        if ".seed-" in backbone_name:
            backbone_name, backbone_seed = backbone_name.split(".seed-")[0], int(
                backbone_name.split("-")[-1]
            )
        backbone = patchcore.backbones.load(backbone_name)
        backbone.name, backbone.seed = backbone_name, backbone_seed

        nn_method = patchcore.common.FaissNN(faiss_on_gpu, FAISS_NUM_WORKERS)

        patchcore_instance = patchcore.patchcore.PatchCore(device)
        patchcore_instance.load(
            backbone=backbone,
            layers_to_extract_from=layers_to_extract_from,
            device=device,
            input_shape=input_shape,
            pretrain_embed_dimension=PRETRAIN_EMBED_DIMENSION,
            target_embed_dimension=TARGET_EMBED_DIMENSION,
            patchsize=PATCHSIZE,
            featuresampler=sampler,
            anomaly_scorer_num_nn=ANOMALY_SCORER_NUM_NN,
            nn_method=nn_method,
        )
        patchcores.append(patchcore_instance)

    return patchcores


def _normalize_input_shape(input_shape):
    # Accept shapes from both old and patched dataset variants.
    # Old variant with tuple imagesize may produce:
    #   (3, (h, w), (h, w))
    if (
        isinstance(input_shape, (tuple, list))
        and len(input_shape) == 3
        and isinstance(input_shape[1], (tuple, list))
    ):
        h, w = int(input_shape[1][0]), int(input_shape[1][1])
        return (3, h, w)
    return tuple(int(x) for x in input_shape)


def main():
    logging.basicConfig(level=logging.INFO)

    run_save_path = patchcore.utils.create_storage_folder(
        RESULTS_PATH, LOG_PROJECT, LOG_GROUP, mode="iterate"
    )
    list_of_dataloaders = _build_dataloaders()

    use_cuda = GPU_ID is not None and torch.cuda.is_available()
    if GPU_ID is not None and not torch.cuda.is_available():
        LOGGER.warning("CUDA is not available. Falling back to CPU.")

    gpu_ids = [GPU_ID] if use_cuda else []
    device = patchcore.utils.set_torch_device(gpu_ids)
    faiss_on_gpu = FAISS_ON_GPU and use_cuda
    if FAISS_ON_GPU and not use_cuda:
        LOGGER.warning("FAISS GPU search disabled because CUDA is unavailable.")

    device_context = (
        torch.cuda.device("cuda:{}".format(device.index))
        if use_cuda and "cuda" in device.type.lower()
        else contextlib.suppress()
    )

    for dataloader_count, dataloaders in enumerate(list_of_dataloaders):
        LOGGER.info(
            "Training dataset [%s] (%d/%d)...",
            dataloaders["training"].name,
            dataloader_count + 1,
            len(list_of_dataloaders),
        )

        patchcore.utils.fix_seeds(SEED, device)
        dataset_name = dataloaders["training"].name

        with device_context:
            torch.cuda.empty_cache()
            imagesize = _normalize_input_shape(
                dataloaders["training"].dataset.imagesize
            )
            sampler = _build_sampler(device)
            patchcore_list = _build_patchcores(imagesize, sampler, device, faiss_on_gpu)
            if len(patchcore_list) > 1:
                LOGGER.info("Utilizing PatchCore Ensemble (N=%d).", len(patchcore_list))

            for i, patchcore_instance in enumerate(patchcore_list):
                torch.cuda.empty_cache()
                if patchcore_instance.backbone.seed is not None:
                    patchcore.utils.fix_seeds(patchcore_instance.backbone.seed, device)
                LOGGER.info("Training models (%d/%d)", i + 1, len(patchcore_list))
                torch.cuda.empty_cache()
                t_fit = time.perf_counter()
                patchcore_instance.fit(dataloaders["training"])
                if LOG_TIMING:
                    LOGGER.info("Fit time: %.2f s", time.perf_counter() - t_fit)

            if SAVE_PATCHCORE_MODEL:
                patchcore_save_path = os.path.join(
                    run_save_path, "models", dataset_name
                )
                os.makedirs(patchcore_save_path, exist_ok=True)
                if LOG_TIMING:
                    LOGGER.info("Saving PatchCore model to: %s", patchcore_save_path)
                    t_save = time.perf_counter()
                for i, patchcore_instance in enumerate(patchcore_list):
                    prepend = (
                        "Ensemble-{}-{}_".format(i + 1, len(patchcore_list))
                        if len(patchcore_list) > 1
                        else ""
                    )
                    patchcore_instance.save_to_path(patchcore_save_path, prepend)
                if LOG_TIMING:
                    LOGGER.info(
                        "Save time: %.2f s", time.perf_counter() - t_save
                    )

        LOGGER.info("\n\n-----\n")

    if SAVE_PATCHCORE_MODEL:
        LOGGER.info("Saved PatchCore model(s) to: %s", run_save_path)


if __name__ == "__main__":
    main()
