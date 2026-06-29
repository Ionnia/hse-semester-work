import marimo

__generated_with = "0.19.9"
app = marimo.App(width="medium", auto_download=["ipynb", "html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1. Получение эмбеддингов

    Решение задачи получения эмбеддингов с использованием библиотеки [Moment](https://github.com/moment-timeseries-foundation-model/moment).
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from momentfm import MOMENTPipeline

    return MOMENTPipeline, mo, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Анализ данных датасета
    """)
    return


@app.cell
def _(pd):
    antares_df = pd.read_csv('./datasets/ANTARES_NEW.csv')
    antares_df.drop('Unnamed: 0', axis=1, inplace=True)
    antares_df.head(3)
    return (antares_df,)


@app.cell
def _(antares_df):
    antares_df.info()
    return


@app.cell
def _(antares_df):
    antares_df.describe()
    return


@app.cell
def _(antares_df):
    antares_df.groupby(['object_id', 'passband']).count().max()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Максимальное количество измерений в наблюдении: 398
    """)
    return


@app.cell
def _(antares_df):
    antares_df.groupby(['object_id', 'passband']).count().min()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Минимальное количество измерений в наблюдении: 11
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Подготовим данные датасета
    """)
    return


@app.cell
def _(antares_df):
    antares_df.head(3)
    return


@app.cell
def _(antares_df):
    # antares_df['flux_scaled_all'] = (antares_df['flux'] - antares_df['flux'].mean())/antares_df['flux'].std()

    antares_df['flux_scaled'] = antares_df.groupby('object_id')['flux'].transform(
        lambda x: (x - x.mean()) / x.std()
    )
    return


@app.cell
def _(antares_df):
    antares_df[['flux_scaled']].head(3)
    return


@app.cell
def _(antares_df):
    antares_df.head(3)
    return


@app.cell
def _(antares_df):
    antares_df['mjd_delta'] = antares_df.groupby(['object_id', 'passband'])['mjd'].diff().fillna(0)

    antares_pb_0_df = antares_df[antares_df.passband == 0]
    antares_pb_1_df = antares_df[antares_df.passband == 1]
    return antares_pb_0_df, antares_pb_1_df


@app.cell
def _(antares_pb_0_df):
    antares_pb_0_df.head(3)
    return


@app.cell
def _(antares_pb_1_df):
    antares_pb_1_df.head(3)
    return


@app.cell
def _(antares_pb_0_df, antares_pb_1_df, np):
    GET_MOMENT_DATA_TENSOR_DROP_COLS = ['object_id', 'mjd', 'passband', 'flux', 'flux_err', 'obj_type', 'peak_time']

    def get_moment_data_tensor(object_id):
        np_pb_0_data = antares_pb_0_df[antares_pb_0_df.object_id == object_id].drop(GET_MOMENT_DATA_TENSOR_DROP_COLS, axis=1).to_numpy().T
        np_pb_1_data = antares_pb_1_df[antares_pb_1_df.object_id == object_id].drop(GET_MOMENT_DATA_TENSOR_DROP_COLS, axis=1).to_numpy().T

        TOTAL_ARR_SIZE = 512

        # Максимальное кол-во наблюдений 398, поэтому не нужна проверка на переполнение пэддинга
        PAD_SIZE_PB_0 = TOTAL_ARR_SIZE - len(np_pb_0_data[0])
        np_pb_0_data = np.array([
            np.pad(np_pb_0_data[0], (0, PAD_SIZE_PB_0)),
            np.pad(np_pb_0_data[1], (0, PAD_SIZE_PB_0)),
            # np.pad(np_pb_0_data[2], (0, PAD_SIZE_PB_0)),
            # np.pad(np_pb_0_data[3], (0, PAD_SIZE_PB_0)),
        ])
        PAD_SIZE_PB_1 = TOTAL_ARR_SIZE - len(np_pb_1_data[0])
        np_pb_1_data = np.array([
            np.pad(np_pb_1_data[0], (0, PAD_SIZE_PB_1)),
            np.pad(np_pb_1_data[1], (0, PAD_SIZE_PB_1)),
            # np.pad(np_pb_1_data[2], (0, PAD_SIZE_PB_1)),
            # np.pad(np_pb_1_data[3], (0, PAD_SIZE_PB_1)),
        ])

        return np.vstack((np_pb_0_data, np_pb_1_data))


    return (get_moment_data_tensor,)


@app.cell
def _(antares_df, get_moment_data_tensor, np):
    unique_object_id_list = list(antares_df['object_id'].unique())

    # Получаем тензор <кол-во объектов> x 8 (4 параметра в 2ух пассбандах) x 512 (все что меньше добавляются нули, чтобы было 512) 
    np_prepared_data = []
    for object_id in unique_object_id_list:
        np_prepared_data.append(get_moment_data_tensor(object_id))

    np_prepared_data = np.array(np_prepared_data)
    np_prepared_data.shape
    return np_prepared_data, unique_object_id_list


@app.cell
def _(MOMENTPipeline):

    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-large", 
        model_kwargs={"task_name": "embedding"},
    )
    model.init()
    return (model,)


@app.cell
def _(np_prepared_data):
    import torch

    moment_input = torch.from_numpy(np_prepared_data).float()
    moment_input.shape
    return moment_input, torch


@app.cell
def _(moment_input):
    moment_input.dtype
    return


@app.cell
def _(model, moment_input, torch):
    from math import ceil

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


    MPS_BATCH_SIZE = 256
    model_mps = model.to(device)

    embeddings = torch.Tensor()
    for idx, moment_input_batch in enumerate(torch.split(moment_input, MPS_BATCH_SIZE, dim=0)):
        print(f'Batch #{idx+1}')
        moment_input_batch_mps = moment_input_batch.to(device)

        with torch.no_grad():
            output = model_mps(x_enc=moment_input_batch_mps)
            embeddings = torch.cat((embeddings, output.embeddings.to('cpu')), dim=0)

    embeddings.shape
    return (embeddings,)


@app.cell
def _(embeddings):
    embeddings_np = embeddings.detach().cpu().numpy()
    return (embeddings_np,)


@app.cell
def _(embeddings_np, pd, unique_object_id_list):
    df = pd.DataFrame(
        embeddings_np
    )
    df.insert(0, "object_id", unique_object_id_list)

    df.to_csv("moment_embeddings.csv")
    return (df,)


@app.cell
def _(df):
    df.head(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Классификация на полученных эмбеддингах

    Подготовим обучающую и тестовую выборки
    """)
    return


@app.cell
def _(antares_df):
    sn_ia_types = ['SN Ia', 'SN Ia-91T', 'SN Ia-pec', 'SN Iax', 'SN Ia-91bg', 'SN Ia-CSM']

    antares_df['target'] = antares_df['obj_type'].isin(sn_ia_types).astype(int)
    antares_df.head(3)
    return


@app.cell
def _(antares_df, embeddings_np, np, unique_object_id_list):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, precision_recall_curve, auc, recall_score, precision_score 


    y = np.array(list(map(lambda object_id: antares_df[antares_df.object_id == object_id]['target'].iloc[0], unique_object_id_list)))
    X = embeddings_np

    X_train, X_val_test, y_train, y_val_test = train_test_split(X, y, train_size=0.8)
    X_val, X_test, y_val, y_test = train_test_split(X_val_test, y_val_test, train_size=0.5)
    return (
        X_test,
        X_train,
        X_val,
        accuracy_score,
        auc,
        log_loss,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        y_test,
        y_train,
        y_val,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Логистическая регрессия
    """)
    return


@app.cell
def _(
    X_test,
    X_train,
    accuracy_score,
    auc,
    log_loss,
    pd,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    y_test,
    y_train,
):
    from sklearn.linear_model import LogisticRegression

    logreg_clf = LogisticRegression()

    logreg_clf.fit(X_train, y_train)

    logreg_y_pred = logreg_clf.predict_proba(X_test)[:, 1]
    logreg_y_pred_binary = 1 * (logreg_y_pred > 0.5)

    logreg_precision, logreg_recall, _ = precision_recall_curve(y_test, logreg_y_pred)
    logreg_pr_auc = auc(logreg_recall, logreg_precision)
    logreg_roc_auc = roc_auc_score(y_test, logreg_y_pred)
    logreg_logloss = log_loss(y_test, logreg_y_pred)
    logreg_acc = accuracy_score(y_test, logreg_y_pred_binary)
    logreg_recall = recall_score(y_test, logreg_y_pred_binary)
    logreg_precision = precision_score(y_test, logreg_y_pred_binary)

    logreg_metrics = [logreg_roc_auc, logreg_pr_auc, logreg_logloss, logreg_acc, logreg_recall, logreg_precision]

    logreg_metrics_df = pd.DataFrame(columns=["ROC_AUC", 'PR-AUC', 'LogLoss', 'Accuracy', 'Recall', 'Precision'], 
                              data=[logreg_metrics])
    logreg_metrics_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### MLP
    """)
    return


@app.cell
def _():
    # from sklearn.neural_network import MLPClassifier

    # mlp_clf = MLPClassifier(hidden_layer_sizes=(512, 32), verbose=True, max_iter=10000)

    # mlp_clf.fit(X_train, y_train)

    # mlp_y_pred = mlp_clf.predict_proba(X_test)[:, 1]
    # mlp_y_pred_binary = 1 * (mlp_y_pred > 0.5)

    # mlp_precision, mlp_recall, _ = precision_recall_curve(y_test, mlp_y_pred)
    # mlp_pr_auc = auc(mlp_recall, mlp_precision)
    # mlp_roc_auc = roc_auc_score(y_test, mlp_y_pred)
    # mlp_logloss = log_loss(y_test, mlp_y_pred)
    # mlp_acc = accuracy_score(y_test, mlp_y_pred_binary)
    # mlp_recall = recall_score(y_test, mlp_y_pred_binary)
    # mlp_precision = precision_score(y_test, mlp_y_pred_binary)

    # mlp_metrics = [mlp_roc_auc, mlp_pr_auc, mlp_logloss, mlp_acc, mlp_recall, mlp_precision]

    # mlp_metrics_df = pd.DataFrame(columns=["ROC_AUC", 'PR-AUC', 'LogLoss', 'Accuracy', 'Recall', 'Precision'], 
    #                           data=[mlp_metrics])
    # mlp_metrics_df
    return


@app.cell
def _(
    X_test,
    X_train,
    X_val,
    accuracy_score,
    auc,
    log_loss,
    np,
    pd,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    y_test,
    y_train,
    y_val,
):
    from sklearn.neural_network import MLPClassifier
    import matplotlib.pyplot as plt

    n_epochs  = 10_000
    patience  = 50     # ранняя остановка: сколько эпох терпеть без улучшения
    min_delta = 1e-6   # минимальное улучшение val_loss, сбрасывающее счётчик
    log_every = 10     # печатать лог каждые N эпох

    mlp_clf = MLPClassifier(random_state=42)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    bad_epochs    = 0
    classes       = np.unique(y_train)

    for epoch in range(1, n_epochs + 1):
        mlp_clf.partial_fit(X_train, y_train, classes=classes if epoch == 1 else None)

        train_loss = mlp_clf.loss_
        val_proba  = mlp_clf.predict_proba(X_val)
        val_loss   = log_loss(y_val, val_proba)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Обновление счётчика ранней остановки
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            bad_epochs    = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(
                    f"Early stop on epoch {epoch} "
                    f"(best val_loss: {best_val_loss:.6f})"
                )
                break

        if epoch % log_every == 0:
            print(
                f"Epoch {epoch:5d}: "
                f"train_loss={train_loss:.6f},  val_loss={val_loss:.6f}"
            )

    mlp_y_pred        = mlp_clf.predict_proba(X_test)[:, 1]
    mlp_y_pred_binary = (mlp_y_pred > 0.5).astype(int)

    mlp_precision_curve, mlp_recall_curve, _ = precision_recall_curve(y_test, mlp_y_pred)

    mlp_metrics_df = pd.DataFrame(
        columns=["ROC_AUC", "PR-AUC", "LogLoss", "Accuracy", "Recall", "Precision"],
        data=[[
            roc_auc_score(y_test, mlp_y_pred),
            auc(mlp_recall_curve, mlp_precision_curve),
            log_loss(y_test, mlp_y_pred),
            accuracy_score(y_test, mlp_y_pred_binary),
            recall_score(y_test, mlp_y_pred_binary),
            precision_score(y_test, mlp_y_pred_binary),
        ]],
    )

    print("\nМетрики MLP на тестовой выборке:")
    print(mlp_metrics_df.to_string(index=False))

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses,   label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Динамика обучения MLP")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return


if __name__ == "__main__":
    app.run()
