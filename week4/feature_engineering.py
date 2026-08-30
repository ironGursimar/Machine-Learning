import numpy as np
import pandas as pd

def create_features(data):
    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    service_columns = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    data["ServiceCount"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["IsLongTermContract"] = (
        data["Contract"] != "Month-to-month"
    ).astype(int)

    data["IsNewCustomer"] = (
        data["tenure"] <= 6
    ).astype(int)

    data["AvgMonthlySpend"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / data["tenure"],
        data["MonthlyCharges"]
    )

    return data
