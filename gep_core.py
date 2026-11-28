"""
Core GEP building blocks ported from the "Useful Functions", "Linkers and
operators" and primitive-set setup cells of the original 2M2P notebook
(Copy_of_A_2M2P_GEP_Walls.ipynb). Logic is preserved as-is; only the
notebook-global style was kept because geppy/DEAP toolboxes are themselves
built as fresh globals per grid-search cell in the original code.
"""
import math
import operator
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import geppy as gep
from deap import base, creator, tools


# ---------------------------------------------------------------------------
# Data import / prep helpers (cell: "Useful Functions")
# ---------------------------------------------------------------------------

def read_any_table(data_imported):
    """Read an xlsx/csv file into a DataFrame, unfiltered (all columns, any
    dtype). Shared by `Import_Data_Common` (numeric-only, used for the
    actual model-input columns) and `data_pipeline.detect_all_columns`
    (which also needs to see non-numeric columns, to recommend them for
    one-hot encoding instead of silently discarding them)."""
    if hasattr(data_imported, "read") or not isinstance(data_imported, str):
        # file-like object (e.g. Streamlit UploadedFile) -> assume excel/csv by name
        name = getattr(data_imported, "name", "")
    else:
        name = data_imported

    if str(name).lower().endswith(".xlsx") or str(name).lower().endswith(".xls"):
        return pd.read_excel(data_imported)
    elif str(name).lower().endswith(".csv"):
        return pd.read_csv(data_imported)
    else:
        raise ValueError(f"File type not recognized for '{name}' (expected .xlsx/.xls/.csv)")


def Import_Data_Common(data_imported, verbose=False):
    """Read an xlsx/csv/html file and keep only numeric columns."""
    clean_data = read_any_table(data_imported).select_dtypes(include=["float64", "int64"])
    if verbose:
        print(clean_data.columns)
        print(clean_data.dtypes)
    return clean_data


def R(h_R, t_R):
    """Pearson-style R used by the notebook's own bookkeeping (not scipy's)."""
    R_top_1 = h_R - np.mean(h_R)
    R_top_2 = t_R - np.mean(t_R)
    R_top = np.sum(np.multiply(R_top_1, R_top_2))

    R_bot_1 = np.sum((h_R - np.mean(h_R)) ** 2)
    R_bot_2 = np.sum((t_R - np.mean(t_R)) ** 2)
    R_bot = np.sqrt(np.multiply(R_bot_1, R_bot_2))

    return R_top / R_bot


def scale_feature(feature, method="Z-Score"):
    """Choose from 'Z-Score', 'Log-Scaling', 'Linear-Scaling', 'MinMax-Standard', 'None'."""
    if method == "Z-Score":
        u = np.mean(feature)
        s = np.std(feature)
        return [(feature[i] - u) / s for i in range(len(feature))]
    elif method == "Log-Scaling":
        return [np.log(feature[i]) for i in range(len(feature))]
    elif method == "None":
        return [feature[i] for i in range(len(feature))]
    elif method == "Linear-Scaling":
        x_max = max(feature)
        x_min = min(feature)
        x_dif = x_max - x_min
        return [(feature[i] - x_min) / x_dif for i in range(len(feature))]
    elif method == "MinMax-Standard":
        data_reshaped = feature.reshape(-1, 1)
        data_scaled = MinMaxScaler().fit_transform(data_reshaped).flatten()
        data_scaled = StandardScaler().fit_transform(data_scaled.reshape(-1, 1)).flatten()
        return data_scaled
    raise ValueError(f"Unknown scaling method: {method}")


def plus_minus_one_accuracy(y_true, y_pred):
    """Compute +/-1 accuracy: correct if prediction is within +/-1 of true label."""
    return np.mean(np.abs(y_true - y_pred) <= 1)


# ---------------------------------------------------------------------------
# Linkers and protected operators (cell: "Linkers and operators")
# ---------------------------------------------------------------------------

def protected_div(x1, x2):
    if abs(x2) < 1e-6:
        return 1
    return x1 / x2


def protected_div2(x1, x2):
    if abs(x2) < 1e-6:
        return 0
    return x1 / x2


def Link_sum_2(x1, x2):
    return x1 + x2


def Link_sum_3(x16, x17, x18):
    return x16 + x17 + x18


def Link_sum_4(x11, x12, x13, x14):
    return x11 + x12 + x13 + x14


def Link_sum_5(x1, x2, x3, x4, x5):
    return x1 + x2 + x3 + x4 + x5


def Link_sum_6(x19, x20, x21, x22, x23, x24):
    return x19 + x20 + x21 + x22 + x23 + x24


def Link_sum_7(x1, x2, x3, x4, x5, x6, x7):
    return x1 + x2 + x3 + x4 + x5 + x6 + x7


# Note: this used to declare 8 parameters but only sum 6 of them (silently
# dropping the last two genes) -- it was never wired into LINKERS below, so
# the bug was inert. Fixed here as part of adding the full 2-10 gene range.
def Link_sum_8(x1, x2, x3, x4, x5, x6, x7, x8):
    return x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8


def Link_sum_9(x1, x2, x3, x4, x5, x6, x7, x8, x9):
    return x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9


def Link_sum_10(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10):
    return x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10


def Square_root(x15):
    if x15 <= 0:
        return 1
    return math.sqrt(x15)


def protected_pow(x1):
    result = x1 ** 2
    return 1 if result > 99999999 else result


def protected_pow_3(x1):
    result = x1 ** 3
    return 1 if result > 99999999 else result


def protected_pow_p1(x1):
    if x1 <= 0:
        return 1
    return x1 ** 0.1


def Link_mult_4(x11, x12, x13, x14):
    return x11 * x12 * x13 * x14


def Link_mult_3(x11, x12, x13):
    return x11 * x12 * x13


def Link_mult_6(x19, x20, x21, x22, x23, x24):
    return x19 * x20 * x21 * x22 * x23 * x24


# Named registry so the UI can offer a dropdown of linker functions. Arity is
# the number of genes (N_genes) a linker expects, matching how gene_range and
# link_range are paired by index in the notebook's control panel.
LINKERS = {
    "sum (operator.add, 2 genes)": (operator.add, 2),
    "mul (operator.mul, 2 genes)": (operator.mul, 2),
    "Link_sum_2 (2 genes)": (Link_sum_2, 2),
    "Link_sum_3 (3 genes)": (Link_sum_3, 3),
    "Link_sum_4 (4 genes)": (Link_sum_4, 4),
    "Link_sum_5 (5 genes)": (Link_sum_5, 5),
    "Link_sum_6 (6 genes)": (Link_sum_6, 6),
    "Link_sum_7 (7 genes)": (Link_sum_7, 7),
    "Link_sum_8 (8 genes)": (Link_sum_8, 8),
    "Link_sum_9 (9 genes)": (Link_sum_9, 9),
    "Link_sum_10 (10 genes)": (Link_sum_10, 10),
    "Link_mult_3 (3 genes)": (Link_mult_3, 3),
    "Link_mult_4 (4 genes)": (Link_mult_4, 4),
    "Link_mult_6 (6 genes)": (Link_mult_6, 6),
}


# ---------------------------------------------------------------------------
# Primitive set / toolbox construction (ported from the "BLOCK 1-8" sections
# repeated inside every grid-search cell in the notebook)
# ---------------------------------------------------------------------------

def build_primitive_set(input_names, simp):
    pset = gep.PrimitiveSet("Main", input_names=input_names)
    pset.add_function(operator.add, 2)
    pset.add_function(operator.sub, 2)
    pset.add_function(protected_div, 2)
    pset.add_function(operator.mul, 2)
    if not simp:
        pset.add_function(protected_pow, 1)
        pset.add_function(protected_pow_3, 1)
        pset.add_function(Square_root, 1)
    pset.add_rnc_terminal()
    return pset


def build_toolbox(pset, h, n_genes, r_in, linker, evaluate_fn, tournsize, individual_class):
    toolbox = gep.Toolbox()
    toolbox.register("rnc_gen", random.randint, a=-10, b=10)
    toolbox.register("gene_gen", gep.GeneDc, pset=pset, head_length=h,
                      rnc_gen=toolbox.rnc_gen, rnc_array_length=r_in)
    toolbox.register("individual", individual_class, gene_gen=toolbox.gene_gen,
                      n_genes=n_genes, linker=linker)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gep.compile_, pset=pset)
    toolbox.register("evaluate", evaluate_fn)
    toolbox.register("select", tools.selTournament, tournsize=int(tournsize))
    toolbox.register("mut_uniform", gep.mutate_uniform, pset=pset, ind_pb=0.05, pb=1)
    toolbox.register("mut_invert", gep.invert, pb=0.1)
    toolbox.register("mut_is_transpose", gep.is_transpose, pb=0.1)
    toolbox.register("mut_ris_transpose", gep.ris_transpose, pb=0.1)
    toolbox.register("mut_gene_transpose", gep.gene_transpose, pb=0.1)
    toolbox.register("cx_1p", gep.crossover_one_point, pb=0.3)
    toolbox.register("cx_2p", gep.crossover_two_point, pb=0.2)
    toolbox.register("cx_gene", gep.crossover_gene, pb=0.1)
    return toolbox


def get_or_create_fitness_individual(name_suffix=""):
    """creator.create() re-registers a class; guard so re-running in Streamlit
    (which re-executes the module-level script) doesn't raise on collision."""
    fitness_name = f"FitnessMin{name_suffix}"
    individual_name = f"Individual{name_suffix}"
    if not hasattr(creator, fitness_name):
        creator.create(fitness_name, base.Fitness, weights=(-1,))
    if not hasattr(creator, individual_name):
        creator.create(individual_name, gep.Chromosome, fitness=getattr(creator, fitness_name))
    return getattr(creator, individual_name)
