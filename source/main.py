# Code of University of Edinburgh, Statistics with Data Science dissertation 2
# Ilyas Mustafazade, s2898624
# Functionality are contained in classes, and called through the main() function (single file)
# Runner code of the earlier models are commented out


import pandas as pd
from pathlib import Path
import csv
from collections import Counter
import re
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
from scipy.stats import chi2
import os
from sklearn.neighbors import LocalOutlierFactor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import gc

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sentence_transformers import SentenceTransformer


class Data:
    DEV_N_ROWS = 100_000

    EMAIL_COLUMNS = [
        "id",
        "date",
        "user",
        "pc",
        "to",
        "cc",
        "bcc",
        "from",
        "activity",
        "size",
        "attachments",
        "content",
    ]

    EMAIL_DTYPES = {
        "id": "string",
        "user": "category",
        "pc": "category",
        "to": "string",
        "cc": "string",
        "bcc": "string",
        "from": "string",
        "activity": "category",
        "size": "Int64",
        "attachments": "string",
    }

    INTERNAL_DOMAIN = "dtaa.com"
    WEBMAIL_DOMAINS = {
        "juno.com",
        "verizon.net",
        "msn.com",
        "charter.net",
        "netzero.com",
        "sbcglobal.net",
        "gmail.com",
        "aol.com",
        "hotmail.com",
        "cox.net",
        "earthlink.net",
        "yahoo.com",
        "comcast.net",
        "optonline.net",
        "bellsouth.net",
    }
    EXTERNAL_BUSINESS_DOMAINS = {
        "hp.com",
        "northropgrumman.com",
        "lockheedmartin.com",
        "boeing.com",
        "harris.com",
        "raytheon.com",
    }

    def __init__(self, data_folder_path: str, smaller: bool = True):
        self.data_folder_path = Path(data_folder_path)
        self.emails_csv_path = self.data_folder_path / "email.csv"
        self.smaller = smaller
        self.emails = None
        self.read()
        self.derive_attachment_count()
        self.validate_schema()
        self.preview_text_fields()
        self.check_dtaa_by_activity()
        self.check_multi_recipient()
        self.inspect_send_non_dtaa()
        self.preview_ldap_directory()
        ldap_dir = Path("./data/LDAP")
        df_jan = self.inspect_ldap_month(ldap_dir / "2010-01.csv")
        self.check_ldap_consistency("./data/LDAP")

    def read(self):
        read_kwargs = dict(dtype=self.EMAIL_DTYPES, parse_dates=["date"])
        if self.smaller:
            self.emails = pd.read_csv(self.emails_csv_path, nrows=Data.DEV_N_ROWS, **read_kwargs)
        else:
            self.emails = pd.read_csv(self.emails_csv_path, **read_kwargs)

    @staticmethod
    def add_attachment_count(df: pd.DataFrame) -> pd.DataFrame:
        has_attachments = df["attachments"].notna() & (df["attachments"] != "")
        df["attachment_count"] = 0
        df.loc[has_attachments, "attachment_count"] = (
            df.loc[has_attachments, "attachments"].str.count(";") + 1
        )
        return df

    def derive_attachment_count(self):
        self.emails = Data.add_attachment_count(self.emails)

    def validate_schema(self):
        actual_cols = [c for c in self.emails.columns if c != "attachment_count"]
        assert (
            actual_cols == self.EMAIL_COLUMNS
        ), f"Column mismatch!\nExpected: {self.EMAIL_COLUMNS}\nGot: {actual_cols}"
        print(f"Schema OK — {len(self.emails):,} rows x {len(actual_cols)} cols")
        print(f"Date range: {self.emails['date'].min()} to {self.emails['date'].max()}")
        print(f"Unique users: {self.emails['user'].nunique()}")

        print("\nActivity counts:")
        print(self.emails["activity"].value_counts())

        print("\nSize summary:")
        print(self.emails["size"].describe())

        print("\nDerived attachment_count summary:")
        print(self.emails["attachment_count"].describe())

        n_missing = self.emails.isna().sum()
        missing_cols = n_missing[n_missing > 0].sort_values(ascending=False)
        print("\nMissing values per column:")
        print(missing_cols if len(missing_cols) else "None")

    def preview_text_fields(self, n=5):
        print(self.emails[["from", "to", "cc", "bcc", "content"]].head(n).to_string())

        is_dtaa = self.emails["from"].str.contains("@dtaa.com", case=False, na=False)
        print(f"\n'from' addresses containing '@dtaa.com': {is_dtaa.mean():.1%}")

    def check_dtaa_by_activity(self):
        is_dtaa = self.emails["from"].str.contains("@dtaa.com", case=False, na=False)
        print(pd.crosstab(self.emails["activity"], is_dtaa, normalize="index"))

    def check_multi_recipient(self):
        n_recipients = self.emails["to"].str.count(";").fillna(0) + 1
        print(n_recipients.describe())
        print(self.emails.loc[n_recipients > 1, "to"].head(3).tolist())

    def inspect_send_non_dtaa(self, n=5):
        send_rows = self.emails[self.emails["activity"] == "Send"]
        is_dtaa = send_rows["from"].str.contains("@dtaa.com", case=False, na=False)
        non_dtaa_sends = send_rows[~is_dtaa]

        print(f"{len(non_dtaa_sends)} of {len(send_rows)} Send rows have non-DTAA 'from'")
        print(non_dtaa_sends[["id", "date", "user", "pc", "from", "to"]].head(n).to_string())

        print("\nSample of 'user' values:")
        print(self.emails["user"].drop_duplicates().head(10).tolist())

    def preview_ldap_directory(self):
        ldap_dir = Path("./data/LDAP")
        files = sorted(ldap_dir.iterdir())
        print(f"{len(files)} files")
        for f in files[:10]:
            print(f.name)
        print("...")
        for f in files[-5:]:
            print(f.name)

    def inspect_ldap_month(self, path):
        df = pd.read_csv(path)
        print(f"{path.name}: {df.shape[0]} rows x {df.shape[1]} cols")
        print(list(df.columns))
        print(df.head())
        print("\nMissing values per column:")
        print(df.isna().sum())
        return df

    def check_ldap_consistency(self, ldap_dir):
        expected_cols = [
            "employee_name",
            "user_id",
            "email",
            "role",
            "projects",
            "business_unit",
            "functional_unit",
            "department",
            "team",
            "supervisor",
        ]
        for path in sorted(Path(ldap_dir).glob("*.csv")):
            df = pd.read_csv(path, nrows=5)
            cols_match = list(df.columns) == expected_cols
            full = pd.read_csv(path, usecols=[0])
            print(f"{path.name}: cols_match={cols_match}, rows={len(full)}")

    def fetch_rows_by_id(self, ids: set, chunksize: int = 500_000) -> pd.DataFrame:
        read_kwargs = dict(dtype=self.EMAIL_DTYPES, parse_dates=["date"])
        matches = []
        n_seen = 0
        for chunk in pd.read_csv(self.emails_csv_path, chunksize=chunksize, **read_kwargs):
            n_seen += len(chunk)
            hit = chunk[chunk["id"].isin(ids)]
            if len(hit):
                matches.append(hit)
            if n_seen % (chunksize * 4) == 0:
                print(f"...scanned {n_seen:,} rows, {sum(len(m) for m in matches)} matches so far")
        result = (
            pd.concat(matches, ignore_index=True)
            if matches
            else pd.DataFrame(columns=self.EMAIL_COLUMNS)
        )
        result = Data.add_attachment_count(result)
        print(f"Scanned {n_seen:,} total rows, found {len(result)}/{len(ids)} requested ids")
        return result

    @staticmethod
    def classify_domain(domain: str) -> str:
        domain = domain.lower()
        if domain == Data.INTERNAL_DOMAIN:
            return "internal"
        if domain in Data.WEBMAIL_DOMAINS:
            return "webmail"
        if domain in Data.EXTERNAL_BUSINESS_DOMAINS:
            return "external_business"
        return "unknown"

    @staticmethod
    def extract_addresses(field: pd.Series) -> pd.Series:
        """Split a ';'-delimited address field into a list of lowercase addresses."""
        return field.fillna("").apply(
            lambda s: [a.strip().lower() for a in s.split(";") if a.strip()]
        )


class LDAP:
    COLUMNS = [
        "employee_name",
        "user_id",
        "email",
        "role",
        "projects",
        "business_unit",
        "functional_unit",
        "department",
        "team",
        "supervisor",
    ]

    def __init__(self, ldap_dir: str):
        self.ldap_dir = Path(ldap_dir)
        self.snapshots = {}
        self.load_all()

    def load_all(self):
        for path in sorted(self.ldap_dir.glob("*.csv")):
            month_key = path.stem
            df = pd.read_csv(path, dtype="string")
            assert list(df.columns) == self.COLUMNS, f"{path.name} schema mismatch"
            df = df.set_index("user_id")
            self.snapshots[month_key] = df
        print(
            f"Loaded {len(self.snapshots)} monthly LDAP snapshots "
            f"({min(self.snapshots)} to {max(self.snapshots)})"
        )

    def snapshot_for(self, date) -> pd.DataFrame:
        """Return the LDAP snapshot in effect for a given date (uses the month it falls in)."""
        month_key = pd.Timestamp(date).strftime("%Y-%m")
        if month_key not in self.snapshots:
            raise KeyError(
                f"No LDAP snapshot for {month_key} "
                f"(available: {min(self.snapshots)}–{max(self.snapshots)})"
            )
        return self.snapshots[month_key]

    def lookup(self, user_id: str, date) -> dict | None:
        """Point-in-time lookup: this user's org info as of the given date."""
        snap = self.snapshot_for(date)
        if user_id not in snap.index:
            return None
        return snap.loc[user_id].to_dict()


class Answers:
    SCHEMAS = {
        "logon": ["id", "date", "user", "pc", "activity"],
        "device": ["id", "date", "user", "pc", "file_tree", "activity"],
        "file": [
            "id",
            "date",
            "user",
            "pc",
            "filename",
            "activity",
            "to_removable_media",
            "from_removable_media",
            "label",
            "content",
        ],
        "email": [
            "id",
            "date",
            "user",
            "pc",
            "to",
            "cc",
            "bcc",
            "from",
            "activity",
            "size",
            "attachments",
            "label",
            "content",
        ],
        "http": ["id", "date", "user", "pc", "url", "activity", "label", "content"],
    }

    def __init__(self, answers_dir: str):
        self.answers_dir = Path(answers_dir)
        self.rows = []
        self.load_all()

    def load_all(self):
        for path in sorted(self.answers_dir.glob("*.csv")):
            scenario_id = path.stem
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for raw_fields in csv.reader(f):
                    if not raw_fields:
                        continue
                    table, fields = raw_fields[0].strip(), raw_fields[1:]
                    schema = self.SCHEMAS.get(table)
                    if schema is None:
                        print(f"Unknown table '{table}' in {path.name}, skipping")
                        continue
                    if len(fields) != len(schema):
                        print(
                            f"Field count mismatch for {table} in {path.name}: "
                            f"expected {len(schema)}, got {len(fields)}"
                        )
                        continue
                    row = dict(zip(schema, fields))
                    row["scenario"] = scenario_id
                    row["table"] = table
                    self.rows.append(row)
        n_scenarios = len(set(r["scenario"] for r in self.rows))
        print(f"Loaded {len(self.rows)} malicious log lines across {n_scenarios} scenarios")

    def malicious_ids(self, table: str) -> set:
        """Ground-truth row IDs for a given source table, e.g. 'email'."""
        return {r["id"] for r in self.rows if r["table"] == table}

    def summary(self):

        by_scenario_table = Counter((r["scenario"], r["table"]) for r in self.rows)
        for (scenario, table), n in sorted(by_scenario_table.items()):
            print(f"scenario {scenario}: {table} x {n}")


class DomainAnalysis:
    ADDRESS_COLS = ["from", "to", "cc", "bcc"]

    def __init__(self, emails_csv_path: str):
        self.emails_csv_path = Path(emails_csv_path)
        self.domain_counts = Counter()

    @staticmethod
    def extract_domains(series: pd.Series) -> list:
        domains = []
        for val in series.dropna():
            for addr in str(val).split(";"):
                addr = addr.strip()
                if "@" in addr:
                    domains.append(addr.split("@")[-1].lower())
        return domains

    def run(self, chunksize: int = 1_000_000):
        read_kwargs = dict(
            dtype={"from": "string", "to": "string", "cc": "string", "bcc": "string"},
            usecols=self.ADDRESS_COLS,
        )
        n_seen = 0
        for chunk in pd.read_csv(self.emails_csv_path, chunksize=chunksize, **read_kwargs):
            for col in self.ADDRESS_COLS:
                self.domain_counts.update(self.extract_domains(chunk[col]))
            n_seen += len(chunk)
            print(f"...scanned {n_seen:,} rows, {len(self.domain_counts)} unique domains so far")

    def summary(self, top_n: int = 40):
        total = sum(self.domain_counts.values())
        print(f"\n{len(self.domain_counts)} unique domains, {total:,} total address occurrences\n")
        for domain, count in self.domain_counts.most_common(top_n):
            print(f"{domain:30s} {count:>10,} ({count/total:.4%})")


class DailyAggregator:
    WEBMAIL_DOMAINS = {
        "juno.com",
        "verizon.net",
        "msn.com",
        "charter.net",
        "netzero.com",
        "sbcglobal.net",
        "gmail.com",
        "aol.com",
        "hotmail.com",
        "cox.net",
        "earthlink.net",
        "yahoo.com",
        "comcast.net",
        "optonline.net",
        "bellsouth.net",
    }
    EXTERNAL_BUSINESS_DOMAINS = {
        "hp.com",
        "northropgrumman.com",
        "lockheedmartin.com",
        "boeing.com",
        "harris.com",
        "raytheon.com",
    }
    INTERNAL_DOMAIN = "dtaa.com"

    DOMAIN_PATTERN = re.compile(
        "|".join(
            re.escape(d) for d in (WEBMAIL_DOMAINS | EXTERNAL_BUSINESS_DOMAINS | {INTERNAL_DOMAIN})
        )
    )

    SUM_COLS = [
        "n_emails",
        "n_sent",
        "n_viewed",
        "total_recipients",
        "n_to_internal",
        "n_to_webmail",
        "n_to_external_business",
        "size_sum",
        "attach_sum",
        "wordcount_sum",
        "ttr_sum",
    ]

    def __init__(self, emails_csv_path: str):
        self.emails_csv_path = Path(emails_csv_path)
        self.partials = []

    def classify_domain(self, domain: str) -> str:
        if domain == self.INTERNAL_DOMAIN:
            return "internal"
        if domain in self.WEBMAIL_DOMAINS:
            return "webmail"
        if domain in self.EXTERNAL_BUSINESS_DOMAINS:
            return "external_business"
        return "unknown"

    def process_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.copy()
        chunk["day"] = chunk["date"].dt.date

        combined = (
            chunk["to"].fillna("") + ";" + chunk["cc"].fillna("") + ";" + chunk["bcc"].fillna("")
        ).str.lower()
        matches = combined.str.findall(self.DOMAIN_PATTERN)
        chunk["n_recipients"] = combined.str.count("@").astype("int64")
        chunk["n_to_internal"] = matches.apply(
            lambda lst: sum(1 for d in lst if d == self.INTERNAL_DOMAIN)
        ).astype("int64")
        chunk["n_to_webmail"] = matches.apply(
            lambda lst: sum(1 for d in lst if d in self.WEBMAIL_DOMAINS)
        ).astype("int64")
        chunk["n_to_external_business"] = matches.apply(
            lambda lst: sum(1 for d in lst if d in self.EXTERNAL_BUSINESS_DOMAINS)
        ).astype("int64")

        has_attach = chunk["attachments"].notna() & (chunk["attachments"] != "")
        chunk["attachment_count"] = 0
        chunk.loc[has_attach, "attachment_count"] = (
            chunk.loc[has_attach, "attachments"].str.count(";") + 1
        )
        chunk["attachment_count"] = chunk["attachment_count"].astype("int64")

        words = chunk["content"].fillna("").str.split()
        chunk["content_wordcount"] = words.apply(len).astype("int64")
        chunk["content_ttr"] = words.apply(lambda w: len(set(w)) / len(w) if w else 0.0).astype(
            "float64"
        )

        chunk["is_sent"] = (chunk["activity"] == "Send").astype("int64")
        chunk["is_viewed"] = (chunk["activity"] == "View").astype("int64")
        chunk["size"] = chunk["size"].astype("float64")
        agg = (
            chunk.groupby(["user", "day"], observed=True)
            .agg(
                n_emails=("id", "count"),
                n_sent=("is_sent", "sum"),
                n_viewed=("is_viewed", "sum"),
                total_recipients=("n_recipients", "sum"),
                n_to_internal=("n_to_internal", "sum"),
                n_to_webmail=("n_to_webmail", "sum"),
                n_to_external_business=("n_to_external_business", "sum"),
                size_sum=("size", "sum"),
                size_max=("size", "max"),
                attach_sum=("attachment_count", "sum"),
                wordcount_sum=("content_wordcount", "sum"),
                ttr_sum=("content_ttr", "sum"),
            )
            .reset_index()
        )
        return agg

    def run(
        self, chunksize: int = 1_000_000, dtypes: dict = None, nrows: int = None
    ) -> pd.DataFrame:
        read_kwargs = dict(dtype=dtypes, parse_dates=["date"])
        if nrows:
            read_kwargs["nrows"] = nrows
        n_seen = 0
        for chunk in pd.read_csv(self.emails_csv_path, chunksize=chunksize, **read_kwargs):
            self.partials.append(self.process_chunk(chunk))
            n_seen += len(chunk)
            print(f"...processed {n_seen:,} rows")

        combined = pd.concat(self.partials, ignore_index=True)
        combined["user"] = combined["user"].astype(str)
        final = (
            combined.groupby(["user", "day"], observed=True)
            .agg(
                n_emails=("n_emails", "sum"),
                n_sent=("n_sent", "sum"),
                n_viewed=("n_viewed", "sum"),
                total_recipients=("total_recipients", "sum"),
                n_to_internal=("n_to_internal", "sum"),
                n_to_webmail=("n_to_webmail", "sum"),
                n_to_external_business=("n_to_external_business", "sum"),
                size_sum=("size_sum", "sum"),
                size_max=("size_max", "max"),
                attach_sum=("attach_sum", "sum"),
                wordcount_sum=("wordcount_sum", "sum"),
                ttr_sum=("ttr_sum", "sum"),
            )
            .reset_index()
        )

        all_users = sorted(final["user"].unique())
        all_days = pd.date_range(final["day"].min(), final["day"].max(), freq="D").date
        full_index = pd.MultiIndex.from_product([all_users, all_days], names=["user", "day"])
        final = final.set_index(["user", "day"]).reindex(full_index).reset_index()

        final[self.SUM_COLS] = final[self.SUM_COLS].fillna(0.0)

        emails_or_nan = final["n_emails"].replace(0, float("nan"))
        final["avg_size"] = final["size_sum"] / emails_or_nan
        final["avg_attachments"] = final["attach_sum"] / emails_or_nan
        final["avg_recipients"] = final["total_recipients"] / emails_or_nan
        final["avg_wordcount"] = final["wordcount_sum"] / emails_or_nan
        final["avg_ttr"] = final["ttr_sum"] / emails_or_nan

        print(
            f"\nFinal table: {len(final):,} user-day rows, {final['user'].nunique()} users, "
            f"{len(all_days)} days ({all_days.min()} to {all_days.max()})"
        )
        print(final.dtypes)
        return final


class Runner:
    @staticmethod
    def sanity_check_scenario4(daily: pd.DataFrame):
        user_rows = daily[daily["user"] == "CDE1846"].copy()
        user_rows["day"] = pd.to_datetime(user_rows["day"])
        user_rows = user_rows.sort_values("day")

        malicious_dates = pd.to_datetime(
            [
                "2011-02-21",
                "2011-03-17",
                "2011-03-22",
                "2011-03-29",
                "2011-04-06",
                "2011-04-07",
                "2011-04-11",
                "2011-04-15",
                "2011-04-25",
            ]
        )
        user_rows["is_malicious_day"] = user_rows["day"].isin(malicious_dates)

        cols = [
            "day",
            "n_emails",
            "n_to_webmail",
            "avg_size",
            "avg_attachments",
            "is_malicious_day",
        ]
        print(user_rows[cols].to_string(index=False))

        print("\nComparison of malicious vs normal days for this user:")
        print(
            user_rows.groupby("is_malicious_day")[["n_emails", "avg_size", "n_to_webmail"]].mean()
        )


class LDAPJoiner:
    def __init__(self, ldap: "LDAP"):
        self.ldap = ldap
        self._long = self._build_long_table()

    def _build_long_table(self) -> pd.DataFrame:
        """Flatten LDAP.snapshots into one long table: user_id, month, role, department."""
        frames = []
        for month_key, snap in self.ldap.snapshots.items():
            sub = snap[["role", "department"]].reset_index()
            sub["month"] = month_key
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)

    def join(self, daily: pd.DataFrame) -> pd.DataFrame:
        daily = daily.copy()
        daily["day"] = pd.to_datetime(daily["day"])
        daily["month"] = daily["day"].dt.strftime("%Y-%m")
        merged = daily.merge(
            self._long, left_on=["user", "month"], right_on=["user_id", "month"], how="left"
        )
        n_missing = merged["role"].isna().sum()
        print(
            f"{n_missing:,} of {len(merged):,} rows have no matching LDAP role "
            f"({n_missing/len(merged):.2%}) — expected for users who left the organisation"
        )
        return merged.drop(columns=["user_id"])


class FeatureChecks:
    @staticmethod
    def sanity_check_scenario2(daily: pd.DataFrame):
        user_rows = daily[daily["user"] == "CMP2946"].copy()
        user_rows["day"] = pd.to_datetime(user_rows["day"])
        user_rows = user_rows.sort_values("day")

        malicious_dates = pd.to_datetime(
            [
                "2011-02-07",
                "2011-02-15",
                "2011-02-18",
                "2011-02-21",
                "2011-02-22",
                "2011-02-24",
                "2011-03-16",
            ]
        )
        user_rows["is_malicious_day"] = user_rows["day"].isin(malicious_dates)

        cols = [
            "day",
            "n_emails",
            "avg_size",
            "avg_attachments",
            "avg_wordcount",
            "avg_ttr",
            "is_malicious_day",
        ]
        print(user_rows[user_rows["n_emails"] > 0][cols].tail(30).to_string(index=False))

        print("\nComparison of malicious vs normal (active) days for this user:")
        active = user_rows[user_rows["n_emails"] > 0]
        print(
            active.groupby("is_malicious_day")[
                ["n_emails", "avg_size", "avg_wordcount", "avg_ttr"]
            ].mean()
        )

    @staticmethod
    def check_weekday_pattern(daily: pd.DataFrame):
        daily = daily.copy()
        daily["day"] = pd.to_datetime(daily["day"])
        daily["weekday"] = daily["day"].dt.day_name()
        daily["is_active"] = daily["n_emails"] > 0

        summary = (
            daily.groupby("weekday")["is_active"]
            .mean()
            .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        )
        print("Proportion of user-days with any email activity, by weekday:")
        print(summary)

    @staticmethod
    def check_feature_correlations(daily: pd.DataFrame):
        active = daily[daily["n_emails"] > 0]
        cols = [
            "n_emails",
            "n_sent",
            "n_viewed",
            "total_recipients",
            "n_to_internal",
            "n_to_webmail",
            "n_to_external_business",
            "avg_size",
            "size_max",
            "avg_attachments",
            "avg_wordcount",
            "avg_ttr",
        ]
        corr = active[cols].corr()
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 20)
        print(corr.round(2))


class BaselineModel:
    FEATURE_COLS = [
        "n_emails",
        "n_sent",
        "n_viewed",
        "total_recipients",
        "n_to_internal",
        "n_to_webmail",
        "n_to_external_business",
        "avg_size",
        "size_max",
        "avg_attachments",
        "avg_wordcount",
        "avg_ttr",
    ]
    MIN_ACTIVE_DAYS = 20

    TRAIN_END_DATE = "2010-07-31"

    def __init__(self, variance_to_keep: float = 0.90, alpha: float = 0.001):
        self.variance_to_keep = variance_to_keep
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=variance_to_keep, svd_solver="full")
        self.user_stats = None
        self.pc_cols = None
        self.chi2_threshold = None

    @staticmethod
    def filter_weekday_active(daily: pd.DataFrame) -> pd.DataFrame:
        df = daily.copy()
        df["day"] = pd.to_datetime(df["day"])
        df["weekday"] = df["day"].dt.dayofweek
        is_weekday = df["weekday"] < 5
        is_active = df["n_emails"] > 0
        return df[is_weekday & is_active].reset_index(drop=True)

    def fit(self, daily: pd.DataFrame):
        """Fit scaler, PCA, and per-user baselines using ONLY the training period."""
        active = self.filter_weekday_active(daily)
        train = active[active["day"] <= pd.Timestamp(self.TRAIN_END_DATE)]
        print(
            f"Training period: {train['day'].min()} to {train['day'].max()} "
            f"({len(train):,} weekday-active user-days)"
        )

        X = train[self.FEATURE_COLS].fillna(0.0).to_numpy()
        X_scaled = self.scaler.fit_transform(X)
        pcs = self.pca.fit_transform(X_scaled)
        print(
            f"PCA: {self.pca.n_components_} components retained "
            f"({self.pca.explained_variance_ratio_.sum():.1%} of variance)"
        )

        self.pc_cols = [f"pc{i+1}" for i in range(pcs.shape[1])]
        self.chi2_threshold = chi2.ppf(1 - self.alpha, df=len(self.pc_cols))
        print(
            f"Chi-squared cutoff at alpha={self.alpha}, df={len(self.pc_cols)}: "
            f"{self.chi2_threshold:.2f}"
        )

        scored_train = train[["user", "day"]].copy()
        scored_train[self.pc_cols] = pcs

        counts = scored_train.groupby("user").size()
        eligible_users = counts[counts >= self.MIN_ACTIVE_DAYS].index
        print(
            f"{len(eligible_users)} of {counts.shape[0]} users have >= {self.MIN_ACTIVE_DAYS} "
            f"active weekday-days IN THE TRAINING PERIOD; "
            f"{counts.shape[0] - len(eligible_users)} skipped (insufficient training history)"
        )

        stats = (
            scored_train[scored_train["user"].isin(eligible_users)]
            .groupby("user")[self.pc_cols]
            .agg(["mean", "std"])
        )
        stats.columns = ["_".join(c) for c in stats.columns]
        self.user_stats = stats

    def score(self, daily: pd.DataFrame, test_only: bool = True) -> pd.DataFrame:
        """Score using the fixed scaler/PCA/baselines from fit(). Defaults to test-period-only."""
        active = self.filter_weekday_active(daily)
        if test_only:
            active = active[active["day"] > pd.Timestamp(self.TRAIN_END_DATE)]

        X = active[self.FEATURE_COLS].fillna(0.0).to_numpy()
        X_scaled = self.scaler.transform(X)
        pcs = self.pca.transform(X_scaled)

        result = active[["user", "day"]].copy()
        result[self.pc_cols] = pcs
        result = result.merge(self.user_stats, on="user", how="left")
        result["scorable"] = result[f"{self.pc_cols[0]}_std"].notna()

        sq_z_sum = np.zeros(len(result))
        for pc in self.pc_cols:
            std_col = result[f"{pc}_std"].replace(0, np.nan)
            z = (result[pc] - result[f"{pc}_mean"]) / std_col
            sq_z_sum += z.fillna(0.0) ** 2

        result["mahalanobis_sq"] = sq_z_sum
        result["flagged"] = result["scorable"] & (result["mahalanobis_sq"] > self.chi2_threshold)
        return result

    def compute_zscore_features(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Personalized per-component z-scores for every weekday-active day (train + test),
        using the scaler/PCA/user baselines already fitted on the training period only."""
        active = self.filter_weekday_active(daily)
        X = active[self.FEATURE_COLS].fillna(0.0).to_numpy()
        X_scaled = self.scaler.transform(X)
        pcs = self.pca.transform(X_scaled)

        result = active[["user", "day"]].copy()
        result[self.pc_cols] = pcs
        result = result.merge(self.user_stats, on="user", how="left")
        result["scorable"] = result[f"{self.pc_cols[0]}_std"].notna()

        self.z_cols = []
        for pc in self.pc_cols:
            std_col = result[f"{pc}_std"].replace(0, np.nan)
            z_col = f"z_{pc}"
            result[z_col] = (result[pc] - result[f"{pc}_mean"]) / std_col
            self.z_cols.append(z_col)

        return result[["user", "day", "scorable"] + self.z_cols]


class LOFModel:
    def __init__(self, n_neighbors: int = 35):
        self.n_neighbors = n_neighbors
        self.lof = None

    def fit(self, z_train: pd.DataFrame, z_cols: list):
        X = z_train.loc[z_train["scorable"], z_cols].fillna(0.0).to_numpy()
        self.lof = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        self.lof.fit(X)
        print(
            f"Fitted a single, pooled LOF model on {len(X):,} personalized training rows "
            f"(z-scored PCA components, {len(z_cols)} dimensions)"
        )

    def score(self, z_df: pd.DataFrame, z_cols: list) -> pd.DataFrame:
        result = z_df.copy()
        result["anomaly_score"] = np.nan
        mask = result["scorable"].to_numpy()
        X = result.loc[mask, z_cols].fillna(0.0).to_numpy()
        result.loc[mask, "anomaly_score"] = -self.lof.score_samples(X)
        return result


class SentenceEmbeddingAggregator:
    """Encodes email content with a frozen pretrained sentence-transformer and
    mean-pools message-level embeddings to the user-day level. No fitting stage:
    the model is a fixed feature extractor, so there is no train/test leakage risk
    at the encoding stage (unlike TF-IDF, which needed a vocabulary fit)."""

    def __init__(
        self,
        emails_csv_path: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 256,
        cache_path: str = None,
    ):
        self.emails_csv_path = Path(emails_csv_path)
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path else None
        self.model = None
        self.embedding_dim = None
        self.content_cols = None

    def _load_model(self):
        if self.model is not None:
            return
        print(f"Loading pretrained sentence encoder: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.content_cols = [f"content_emb_{i}" for i in range(self.embedding_dim)]
        print(f"Embedding dimension: {self.embedding_dim}")

    def transform_to_daily(self, chunksize: int = 200_000, max_rows: int = None) -> pd.DataFrame:
        self._load_model()

        if self.cache_path and self.cache_path.exists():
            print(f"Loading cached embeddings from {self.cache_path}")
            cached = pd.read_parquet(self.cache_path)
            self.content_cols = [c for c in cached.columns if c.startswith("content_emb_")]
            return cached

        partials = []
        n_seen = 0
        for chunk in pd.read_csv(
            self.emails_csv_path,
            usecols=["date", "user", "content"],
            dtype={"user": "category", "content": "string"},
            parse_dates=["date"],
            chunksize=chunksize,
        ):
            if max_rows is not None and n_seen >= max_rows:
                break
            if max_rows is not None and n_seen + len(chunk) > max_rows:
                chunk = chunk.iloc[: max_rows - n_seen]

            chunk["day"] = chunk["date"].dt.date
            texts = chunk["content"].fillna("").tolist()
            embeddings = self.model.encode(
                texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
            ).astype("float32")
            emb_df = pd.DataFrame(embeddings, columns=self.content_cols, index=chunk.index)
            emb_df["user"] = chunk["user"].astype(str)
            emb_df["day"] = chunk["day"]
            partials.append(emb_df.groupby(["user", "day"], observed=True).mean().reset_index())

            n_seen += len(chunk)
            print(f"...embedded {n_seen:,} rows")
            del embeddings, emb_df

        combined = pd.concat(partials, ignore_index=True)
        del partials
        daily_content = combined.groupby(["user", "day"], observed=True).mean().reset_index()
        del combined
        gc.collect()
        print(
            f"Embedding feature table: {len(daily_content):,} user-day rows, "
            f"{self.embedding_dim} dims"
        )

        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            daily_content.to_parquet(self.cache_path)
            print(f"Cached embeddings to {self.cache_path}")
        return daily_content


class BlockwisePcaModel:
    """Reduces the metadata block and the content-embedding block with two
    INDEPENDENT StandardScaler+PCA pipelines, so neither block's PCA computation is
    distorted by the other, then concatenates the resulting components. Mirrors
    BaselineModel's fit/compute_zscore_features mechanics (weekday-active filter,
    MIN_ACTIVE_DAYS gate, per-user mean/std baselines, train-period-only fitting) --
    reuses BaselineModel.filter_weekday_active/MIN_ACTIVE_DAYS/TRAIN_END_DATE rather
    than redefining them.

    max_components_content hard-caps the content block's dimensionality regardless
    of variance_to_keep_content: sentence embeddings can need well over 100
    components to reach a high variance target (unlike metadata, embedding variance
    is spread thinly across many directions), and every one of those dimensions
    costs memory downstream (per-user mean/std columns, z-scored columns, and the
    autoencoder's input layer). Capping this is a memory/tractability decision, not
    a signal-quality one -- state it as such in the report.
    """

    def __init__(
        self,
        metadata_cols: list,
        content_cols: list,
        variance_to_keep_meta: float = 0.90,
        variance_to_keep_content: float = 0.90,
        max_components_content: int = 50,
        alpha: float = 0.001,
    ):
        self.metadata_cols = metadata_cols
        self.content_cols = content_cols
        self.alpha = alpha
        self.max_components_content = max_components_content
        self.scaler_meta = StandardScaler()
        self.pca_meta = PCA(n_components=variance_to_keep_meta, svd_solver="full")
        self.scaler_content = StandardScaler()
        self.pca_content = PCA(n_components=variance_to_keep_content, svd_solver="full")
        self.pc_cols = None
        self.user_stats = None
        self.chi2_threshold = None
        self.z_cols = None

    def _fit_content_pca(self, X_content_scaled: np.ndarray) -> np.ndarray:
        Xc = self.pca_content.fit_transform(X_content_scaled)
        if self.pca_content.n_components_ > self.max_components_content:
            print(
                f"Content PCA wanted {self.pca_content.n_components_} components to reach "
                f"the variance target; capping at {self.max_components_content} for memory "
                f"and tractability (variance retained will be lower than the target)."
            )
            self.pca_content = PCA(n_components=self.max_components_content, svd_solver="full")
            Xc = self.pca_content.fit_transform(X_content_scaled)
        return Xc

    def _transform_blocks(self, df: pd.DataFrame, fit: bool):
        X_meta = df[self.metadata_cols].fillna(0.0).to_numpy(dtype="float32")
        X_content = df[self.content_cols].fillna(0.0).to_numpy(dtype="float32")
        if fit:
            Xm = self.pca_meta.fit_transform(self.scaler_meta.fit_transform(X_meta))
            Xc = self._fit_content_pca(self.scaler_content.fit_transform(X_content))
        else:
            Xm = self.pca_meta.transform(self.scaler_meta.transform(X_meta))
            Xc = self.pca_content.transform(self.scaler_content.transform(X_content))
        del X_meta, X_content
        return Xm.astype("float32"), Xc.astype("float32")

    def fit(self, daily: pd.DataFrame):
        active = BaselineModel.filter_weekday_active(daily)
        train = active[active["day"] <= pd.Timestamp(BaselineModel.TRAIN_END_DATE)]
        print(
            f"Training period: {train['day'].min()} to {train['day'].max()} "
            f"({len(train):,} weekday-active user-days)"
        )

        Xm, Xc = self._transform_blocks(train, fit=True)
        print(
            f"Metadata block PCA: {self.pca_meta.n_components_} components "
            f"({self.pca_meta.explained_variance_ratio_.sum():.1%} of metadata variance)"
        )
        print(
            f"Content block PCA: {self.pca_content.n_components_} components "
            f"({self.pca_content.explained_variance_ratio_.sum():.1%} of content variance)"
        )

        meta_cols = [f"meta_pc{i+1}" for i in range(Xm.shape[1])]
        content_cols = [f"content_pc{i+1}" for i in range(Xc.shape[1])]
        self.pc_cols = meta_cols + content_cols
        self.chi2_threshold = chi2.ppf(1 - self.alpha, df=len(self.pc_cols))
        print(
            f"Chi-squared cutoff at alpha={self.alpha}, df={len(self.pc_cols)}: "
            f"{self.chi2_threshold:.2f}"
        )

        pcs_df = pd.DataFrame(
            np.concatenate([Xm, Xc], axis=1),
            columns=self.pc_cols,
            index=train.index,
            dtype="float32",
        )
        scored_train = pd.concat(
            [train[["user", "day"]].reset_index(drop=True), pcs_df.reset_index(drop=True)], axis=1
        )
        del Xm, Xc, pcs_df
        gc.collect()

        counts = scored_train.groupby("user").size()
        eligible_users = counts[counts >= BaselineModel.MIN_ACTIVE_DAYS].index
        print(
            f"{len(eligible_users)} of {counts.shape[0]} users have >= "
            f"{BaselineModel.MIN_ACTIVE_DAYS} active weekday-days IN THE TRAINING PERIOD; "
            f"{counts.shape[0] - len(eligible_users)} skipped (insufficient training history)"
        )

        stats = (
            scored_train[scored_train["user"].isin(eligible_users)]
            .groupby("user")[self.pc_cols]
            .agg(["mean", "std"])
        )
        stats.columns = ["_".join(c) for c in stats.columns]
        self.user_stats = stats.astype("float32")
        del scored_train
        gc.collect()

    def compute_zscore_features(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Mirrors BaselineModel.compute_zscore_features: returns ONLY user, day,
        scorable, and the z-score columns -- not the raw PCA scores or the merged
        per-user mean/std columns, which is what let this blow up in memory before."""
        active = BaselineModel.filter_weekday_active(daily)
        Xm, Xc = self._transform_blocks(active, fit=False)

        n_meta = Xm.shape[1]
        pcs_df = pd.DataFrame(
            np.concatenate([Xm, Xc], axis=1),
            columns=self.pc_cols,
            index=active.index,
            dtype="float32",
        )
        del Xm, Xc

        result = pd.concat(
            [active[["user", "day"]].reset_index(drop=True), pcs_df.reset_index(drop=True)], axis=1
        )
        del pcs_df
        result = result.merge(self.user_stats, on="user", how="left")
        result["scorable"] = result[f"{self.pc_cols[0]}_std"].notna()

        self.z_cols = []
        for pc in self.pc_cols:
            std_col = result[f"{pc}_std"].replace(0, np.nan)
            z_col = f"z_{pc}"
            result[z_col] = ((result[pc] - result[f"{pc}_mean"]) / std_col).astype("float32")
            self.z_cols.append(z_col)

        slim = result[["user", "day", "scorable"] + self.z_cols].copy()
        del result
        gc.collect()
        return slim


class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 16, bottleneck_dim: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderModel:
    """Single, pooled autoencoder fit on personalised (per-user z-scored) PCA
    components -- same pooling pattern as LOFModel, for the same reason: the
    z-scoring already encodes each user's own baseline, so a pooled reconstruction
    model still measures deviation from that baseline while additionally learning
    shared structure across users."""

    def __init__(
        self,
        hidden_dim: int = 16,
        bottleneck_dim: int = 6,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 256,
        weight_decay: float = 1e-5,
        seed: int = 0,
    ):
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.seed = seed
        self.model = None

    def fit(self, z_train: pd.DataFrame, z_cols: list):
        torch.manual_seed(self.seed)
        X = z_train.loc[z_train["scorable"], z_cols].fillna(0.0).to_numpy(dtype="float32")
        X_t = torch.from_numpy(X)

        self.model = DenoisingAutoencoder(
            input_dim=X.shape[1], hidden_dim=self.hidden_dim, bottleneck_dim=self.bottleneck_dim
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(X_t), batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch.size(0)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  epoch {epoch+1}/{self.epochs}: mean reconstruction MSE = {epoch_loss/len(X):.4f}"
                )

        print(
            f"Fitted a single, pooled autoencoder on {len(X):,} personalized training rows "
            f"({X.shape[1]}-dim PCA space, bottleneck={self.bottleneck_dim})"
        )

    def score(self, z_df: pd.DataFrame, z_cols: list) -> pd.DataFrame:
        result = z_df[["user", "day", "scorable"]].copy()
        result["anomaly_score"] = np.nan
        mask = z_df["scorable"].to_numpy()
        X = z_df.loc[mask, z_cols].fillna(0.0).to_numpy(dtype="float32")

        self.model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(X)
            recon = self.model(X_t)
            mse = ((recon - X_t) ** 2).mean(dim=1).numpy()
        result.loc[mask, "anomaly_score"] = mse
        return result


class LateFusionAnomalyModel:
    """Combines the metadata block's LOF score with a content-embedding
    autoencoder (50-dim PCA input -> 6-dim bottleneck, genuine compression).

    An autoencoder was tried for the metadata side too, but with only 6 input
    dimensions (already PCA-compressed to that size), a bottleneck of 6 is not a
    bottleneck at all: the network learns the identity mapping, reconstruction
    error collapses to ~0 for every row with near-zero variance, and standardising
    that near-zero error before combining it injects noise rather than signal.
    LOF has no equivalent degenerate configuration and is already validated as a
    strong detector on this exact feature space, so it is reused here rather than
    tuning a second autoencoder around a problem that doesn't need one."""

    def __init__(
        self,
        meta_z_cols: list,
        content_z_cols: list,
        lof_kwargs: dict = None,
        ae_kwargs: dict = None,
    ):
        lof_kwargs = lof_kwargs or {}
        ae_kwargs = ae_kwargs or {}
        self.meta_z_cols = meta_z_cols
        self.content_z_cols = content_z_cols
        self.meta_lof = LOFModel(**lof_kwargs)
        self.content_ae = AutoencoderModel(**ae_kwargs)
        self.meta_err_mean = None
        self.meta_err_std = None
        self.content_err_mean = None
        self.content_err_std = None

    def fit(self, z_train: pd.DataFrame):
        print("Fitting metadata-block LOF...")
        self.meta_lof.fit(z_train, self.meta_z_cols)
        print("Fitting content-embedding-block autoencoder...")
        self.content_ae.fit(z_train, self.content_z_cols)

        meta_train_scored = self.meta_lof.score(z_train, self.meta_z_cols)
        content_train_scored = self.content_ae.score(z_train, self.content_z_cols)
        m = meta_train_scored.loc[meta_train_scored["scorable"], "anomaly_score"]
        c = content_train_scored.loc[content_train_scored["scorable"], "anomaly_score"]
        self.meta_err_mean, self.meta_err_std = float(m.mean()), float(m.std())
        self.content_err_mean, self.content_err_std = float(c.mean()), float(c.std())
        print(
            f"Metadata-block (LOF) training score: mean={self.meta_err_mean:.4f}, std={self.meta_err_std:.4f}"
        )
        print(
            f"Content-block (AE) training error: mean={self.content_err_mean:.4f}, std={self.content_err_std:.4f}"
        )

    def score(
        self, z_test: pd.DataFrame, weight_meta: float = 0.5, weight_content: float = 0.5
    ) -> pd.DataFrame:
        meta_scored = self.meta_lof.score(z_test, self.meta_z_cols)
        content_scored = self.content_ae.score(z_test, self.content_z_cols)

        result = meta_scored[["user", "day", "scorable"]].copy()
        meta_z = (meta_scored["anomaly_score"] - self.meta_err_mean) / self.meta_err_std
        content_z = (content_scored["anomaly_score"] - self.content_err_mean) / self.content_err_std

        result["meta_component"] = meta_z
        result["content_component"] = content_z
        result["anomaly_score"] = weight_meta * meta_z.fillna(
            0.0
        ) + weight_content * content_z.fillna(0.0)
        return result


class EmbeddingFeatures:
    """Thin helper so main() stays a wiring script rather than doing data assembly
    itself -- the one function-shaped piece of logic left outside a class is main()
    itself, per your instruction."""

    @staticmethod
    def build_fused_daily(daily: pd.DataFrame, email_csv_path: str, cache_path: str = None):
        aggregator = SentenceEmbeddingAggregator(
            emails_csv_path=email_csv_path, cache_path=cache_path
        )
        daily_content = aggregator.transform_to_daily()

        daily = daily.copy()
        daily["day"] = pd.to_datetime(daily["day"]).dt.date
        daily_content["day"] = pd.to_datetime(daily_content["day"]).dt.date

        fused = daily.merge(daily_content, on=["user", "day"], how="left")
        fused[aggregator.content_cols] = fused[aggregator.content_cols].fillna(0.0)
        del daily_content
        gc.collect()
        return fused, aggregator.content_cols


class Validation:
    @staticmethod
    def check_known_case(scored: pd.DataFrame, user: str, malicious_dates: list, label: str):
        user_scored = scored[scored["user"] == user].copy()
        if not user_scored["scorable"].any():
            print(f"{label} ({user}): not scorable (insufficient training history)")
            return

        user_scored = user_scored.sort_values("mahalanobis_sq", ascending=False).reset_index(
            drop=True
        )
        user_scored["rank_within_user"] = user_scored.index + 1
        malicious_dates = pd.to_datetime(malicious_dates)

        hits = user_scored[user_scored["day"].isin(malicious_dates)]
        print(
            f"\n{label} ({user}) -- rank within their own {len(user_scored)}-day TEST-period history:"
        )
        print(hits[["day", "mahalanobis_sq", "rank_within_user", "flagged"]].to_string(index=False))


class Evaluation:
    @staticmethod
    def build_ground_truth(emails_csv_path: str, answers_dir: str) -> pd.DataFrame:
        """Map malicious email rows to (user, day, scenario), deduplicated."""
        answers = Answers(answers_dir)
        email_ids = answers.malicious_ids("email")

        data_folder = os.path.dirname(emails_csv_path) or "."
        data = Data(data_folder_path=data_folder, smaller=False)
        malicious_emails = data.fetch_rows_by_id(email_ids)

        answers_email = {r["id"]: r for r in answers.rows if r["table"] == "email"}
        malicious_emails["scenario"] = malicious_emails["id"].map(
            lambda i: answers_email[i]["scenario"]
        )
        malicious_emails["day"] = pd.to_datetime(malicious_emails["date"]).dt.normalize()

        ground_truth = malicious_emails[["user", "day", "scenario"]].drop_duplicates()
        print(
            f"Ground truth: {len(ground_truth)} distinct (user, day) malicious pairs "
            f"across {ground_truth['scenario'].nunique()} scenarios"
        )
        return ground_truth

    @staticmethod
    def evaluate(scored: pd.DataFrame, ground_truth: pd.DataFrame, train_end_date: str):
        train_end = pd.Timestamp(train_end_date)
        gt_test = ground_truth[ground_truth["day"] > train_end].drop_duplicates(
            subset=["user", "day"]
        )

        scored = scored.copy()
        scored["day"] = pd.to_datetime(scored["day"])

        merged = gt_test.merge(
            scored[["user", "day", "flagged", "scorable"]], on=["user", "day"], how="left"
        )
        merged["in_scope"] = merged["scorable"] == True
        merged["flagged"] = merged["flagged"] == True

        n_total = len(gt_test)
        n_in_scope = int(merged["in_scope"].sum())
        n_out_of_scope = n_total - n_in_scope
        n_detected = int(merged.loc[merged["in_scope"], "flagged"].sum())

        print(f"\nGround truth malicious user-days in TEST period: {n_total}")
        print(f"  In scope (weekday, active, sufficient training history): {n_in_scope}")
        print(
            f"  Out of scope (weekend / inactive / insufficient training history): {n_out_of_scope}"
        )

        print("\nBreakdown by scenario:")
        print(
            merged.groupby("scenario").agg(
                n_days=("day", "count"),
                n_in_scope=("in_scope", "sum"),
                n_flagged=("flagged", "sum"),
            )
        )

        n_flagged_total = int(scored["flagged"].sum())
        n_scorable_total = int(scored["scorable"].sum())
        n_tp = n_detected
        n_fp = n_flagged_total - n_tp
        precision = n_tp / n_flagged_total if n_flagged_total else float("nan")
        recall = n_tp / n_in_scope if n_in_scope else float("nan")

        print(
            f"\nOverall test-period result (n={n_scorable_total:,} scorable weekday-active user-days):"
        )
        print(
            f"  Flagged: {n_flagged_total:,} ({n_flagged_total/n_scorable_total:.3%} of scorable days)"
        )
        print(f"  True positives: {n_tp}")
        print(f"  False positives: {n_fp:,}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall (of in-scope malicious days): {recall:.4f}")

        return merged


class WorkloadSweep:
    @staticmethod
    def add_daily_rank(scored: pd.DataFrame, score_col: str = "mahalanobis_sq") -> pd.DataFrame:
        ranked = scored[scored["scorable"]].copy()
        ranked["day"] = pd.to_datetime(ranked["day"])
        ranked["rank_in_day"] = ranked.groupby("day")[score_col].rank(
            method="first", ascending=False
        )
        ranked["n_scorable_day"] = ranked.groupby("day")[score_col].transform("count")
        ranked["rank_pct"] = ranked["rank_in_day"] / ranked["n_scorable_day"]
        return ranked

    @staticmethod
    def sweep(
        ranked: pd.DataFrame, ground_truth: pd.DataFrame, train_end_date: str, workload_levels: list
    ) -> pd.DataFrame:
        train_end = pd.Timestamp(train_end_date)
        gt_test = ground_truth[ground_truth["day"] > train_end].drop_duplicates(
            subset=["user", "day"]
        )

        merged = gt_test.merge(ranked[["user", "day", "rank_pct"]], on=["user", "day"], how="left")
        merged["in_scope"] = merged["rank_pct"].notna()
        n_in_scope = int(merged["in_scope"].sum())
        n_test_days = ranked["day"].nunique()

        rows = []
        for level in workload_levels:
            n_flagged = int((ranked["rank_pct"] <= level).sum())
            merged["flagged_at_level"] = merged["in_scope"] & (merged["rank_pct"] <= level)
            n_tp = int(merged["flagged_at_level"].sum())
            recall = n_tp / n_in_scope if n_in_scope else float("nan")

            scenario_recall = (
                merged[merged["in_scope"]].groupby("scenario")["flagged_at_level"].mean()
            )
            row = {
                "workload_level": level,
                "avg_flags_per_day": n_flagged / n_test_days,
                "total_flagged": n_flagged,
                "true_positives": n_tp,
                "recall_overall": recall,
            }
            for scenario, val in scenario_recall.items():
                row[f"recall_scenario_{scenario}"] = val
            rows.append(row)

        return pd.DataFrame(rows)


def build_embedding_daily_features(
    daily: pd.DataFrame, email_csv_path: str, cache_path: str = None
):
    aggregator = SentenceEmbeddingAggregator(emails_csv_path=email_csv_path, cache_path=cache_path)
    daily_content = aggregator.transform_to_daily()

    daily = daily.copy()
    daily["day"] = pd.to_datetime(daily["day"]).dt.date
    daily_content["day"] = pd.to_datetime(daily_content["day"]).dt.date

    fused = daily.merge(daily_content, on=["user", "day"], how="left")
    fused[aggregator.content_cols] = fused[aggregator.content_cols].fillna(0.0)
    return fused, aggregator.content_cols


def main():
    # data = Data(data_folder_path="./data", smaller=True)

    # ldap = LDAP("./data/LDAP")
    # info = ldap.lookup("ATH0225", "2010-01-02")
    # print(info)

    # answers = Answers("./data/answers")
    # answers.summary()
    # email_ids = answers.malicious_ids("email")
    # print(f"\n{len(email_ids)} malicious email.csv row IDs identified")

    # malicious_emails = data.fetch_rows_by_id(email_ids)

    # answers_email = {r["id"]: r for r in answers.rows if r["table"] == "email"}
    # malicious_emails["scenario"] = malicious_emails["id"].map(
    #     lambda i: answers_email[i]["scenario"]
    # )
    # malicious_emails["label"] = malicious_emails["id"].map(lambda i: answers_email[i]["label"])

    # for scenario in sorted(malicious_emails["scenario"].unique()):
    #     sub = malicious_emails[malicious_emails["scenario"] == scenario]
    #     print(f"\n=== Scenario {scenario} ({len(sub)} email rows) ===")
    #     print(
    #         sub[
    #             ["date", "user", "from", "to", "activity", "size", "attachment_count", "label"]
    #         ].to_string()
    #     )

    # analysis = DomainAnalysis("./data/email.csv")
    # analysis.run()
    # analysis.summary(top_n=40)
    daily = pd.read_csv("./data/daily_features_full.csv")
    ground_truth = Evaluation.build_ground_truth("./data/email.csv", "./data/answers")

    # baseline = BaselineModel(variance_to_keep=0.90, alpha=0.001)
    # baseline.fit(daily)  # fits scaler + PCA + per-user baselines, training period only

    # z_all = baseline.compute_zscore_features(daily)
    # z_all["day"] = pd.to_datetime(z_all["day"])
    train_end = pd.Timestamp(BaselineModel.TRAIN_END_DATE)
    # z_train = z_all[z_all["day"] <= train_end]
    # z_test = z_all[z_all["day"] > train_end]

    # lof_model = LOFModel(n_neighbors=35)
    # lof_model.fit(z_train, baseline.z_cols)
    # lof_scored = lof_model.score(z_test, baseline.z_cols)

    # ranked = WorkloadSweep.add_daily_rank(lof_scored, score_col="anomaly_score")
    workload_levels = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
    # sweep_results = WorkloadSweep.sweep(
    #     ranked, ground_truth, BaselineModel.TRAIN_END_DATE, workload_levels
    # )

    # pd.set_option("display.width", 200)
    # print(sweep_results.to_string(index=False))
    # sweep_results.to_csv("./data/lof_pooled_sweep_results.csv", index=False)

    # Model 3
    fused_daily, content_cols = EmbeddingFeatures.build_fused_daily(
        daily, "./data/email.csv", cache_path="./data/embeddings_cache.parquet"
    )

    blockwise = BlockwisePcaModel(
        metadata_cols=BaselineModel.FEATURE_COLS,
        content_cols=content_cols,
        variance_to_keep_meta=0.90,
        variance_to_keep_content=0.90,
        max_components_content=50,
        alpha=0.001,
    )
    blockwise.fit(fused_daily)

    z_all_emb = blockwise.compute_zscore_features(fused_daily)
    del fused_daily
    gc.collect()

    z_all_emb["day"] = pd.to_datetime(z_all_emb["day"])
    z_train_emb = z_all_emb[z_all_emb["day"] <= train_end]
    z_test_emb = z_all_emb[z_all_emb["day"] > train_end]

    meta_z_cols = [c for c in blockwise.z_cols if c.startswith("z_meta_pc")]
    content_z_cols = [c for c in blockwise.z_cols if c.startswith("z_content_pc")]

    late_fusion = LateFusionAnomalyModel(
        meta_z_cols,
        content_z_cols,
        lof_kwargs={"n_neighbors": 35},
        ae_kwargs={"bottleneck_dim": 6},
    )
    late_fusion.fit(z_train_emb)
    emb_scored = late_fusion.score(z_test_emb, weight_meta=0.5, weight_content=0.5)

    ranked_emb = WorkloadSweep.add_daily_rank(emb_scored, score_col="anomaly_score")
    sweep_results_emb = WorkloadSweep.sweep(
        ranked_emb, ground_truth, BaselineModel.TRAIN_END_DATE, workload_levels
    )
    print(sweep_results_emb.to_string(index=False))
    sweep_results_emb.to_csv("./data/embedding_latefusion_sweep_results.csv", index=False)


if __name__ == "__main__":
    main()
