"""Export the four tables in the final paper as long-form CSV files."""

import pandas as pd

import prepare_data as data


USER_METHODS = {
    "baseline": "hsel",
    "gradient": "grad_mm1",
    "random_shifts": "bon_mm1",
    "steering": "steer_mm1",
    "proposed": "cb",
    "oracle": "oracle",
}
ATTACK_METHODS = dict(USER_METHODS, baseline="undef", gradient="grad_mm0",
                      random_shifts="bon_mm0", steering="steer_mm0")


def user_means(boxes, methods, models=data.MODELS):
    rows = []
    for model in models:
        d = boxes[boxes.model == model]
        for group in data.GROUPS:
            subset = d if group == "all" else d[d.group == group]
            # Match the paper by giving each of the ten datasets equal weight.
            means = subset.groupby("subset")[list(methods.values())].mean().mean()
            rows.extend({"model": model, "group": group, "method": name, "iou": means[col]}
                        for name, col in methods.items())
    return pd.DataFrame(rows)


def robustness(boxes):
    methods = tuple(USER_METHODS.values())
    names = {method: name for name, method in USER_METHODS.items()}
    frames = []
    for values, metric in ((data.deciles(boxes, methods), "gap"), (data.within_std(boxes, methods), "std")):
        values = values.loc[(values.block == "all") & values.model.isin(data.MODELS),
                            ["model", "method", metric, f"{metric}_lo", f"{metric}_hi"]].copy()
        values.columns = ["model", "method", "value", "ci95_lo", "ci95_hi"]
        values["metric"] = metric
        values["method"] = values.method.map(names)
        values["ci95_half_width"] = (values.ci95_hi - values.ci95_lo) / 2
        frames.append(values)
    return pd.concat(frames, ignore_index=True)


def main():
    boxes = data.load_mp()
    attacks = data.reproduced(data.load_cs()).query("kind == 'bad'")
    user = user_means(boxes, {name: data.METHODS[key] for name, key in USER_METHODS.items()})
    attack = attacks.groupby("model")[list(data.CS_METHODS.values())].mean()
    table3 = pd.DataFrame(
        {"model": model, "method": name, "iou": attack.loc[model, data.CS_METHODS[key]],
         "n_attacks": int((attacks.model == model).sum())}
        for model in data.MODELS for name, key in ATTACK_METHODS.items()
    )
    transfer_methods = {"baseline": "hsel", "proposed": "cb", "sam3_selector": "cbT"}
    cols = {name: data.METHODS[key] if key != "cbT" else "cbT_iou" for name, key in transfer_methods.items()}
    transfer = user_means(boxes, cols, models=("SAM", "SAM2.1"))
    transfer["attack_iou"] = [
        attack.loc[row.model, data.CS_METHODS["undef" if row.method == "baseline" else transfer_methods[row.method]]]
        for row in transfer.itertuples(index=False)
    ]
    transfer = transfer.rename(columns={"iou": "user_iou"})
    out = data.ROOT / "reports" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for number, table in enumerate((user, robustness(boxes), table3, transfer), 1):
        path = out / f"table_{number}.csv"
        table.to_csv(path, index=False, float_format="%.9f")
        print(path)


if __name__ == "__main__":
    main()
