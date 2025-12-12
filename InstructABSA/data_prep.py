from datasets import Dataset
from datasets.dataset_dict import DatasetDict


class DatasetLoader:
    def __init__(self, train_df_id=None, test_df_id=None, val_df_id=None, 
                 train_df_ood=None, test_df_ood=None, val_df_ood=None, sample_size=1):

        self.train_df_id = train_df_id.sample(frac=sample_size, random_state=1999) if train_df_id is not None else None
        self.test_df_id = test_df_id
        self.val_df_id = val_df_id

        self.train_df_ood = train_df_ood
        self.test_df_ood = test_df_ood
        self.val_df_ood = val_df_ood


    def reconstruct_strings(self, df, col):
        reconstructed_col = []
        for text in df[col]:
            if text != '[]' and isinstance(text, str):
                text = text.replace('[', '').replace(']', '').replace('{', '').replace('}', '').split(", '")
                req_list = []
                for idx, pair in enumerate(text):
                    splitter = ': ' if ': ' in pair else ':'
                    if idx % 2 == 0:
                        reconstructed_dict = {}
                        reconstructed_dict[pair.split(splitter)[0].replace("'", '')] = pair.split(splitter)[1].replace("'", '')
                    else:
                        reconstructed_dict[pair.split(splitter)[0].replace("'", '')] = pair.split(splitter)[1].replace("'", '')
                        req_list.append(reconstructed_dict)
            else:
                req_list = text
            reconstructed_col.append(req_list)

        df[col] = reconstructed_col
        return df


    def extract_rowwise_aspect_polarity(self, df, on, key, min_val=None):
        try:
            df.iloc[0][on][0][key]
        except:
            df = self.reconstruct_strings(df, on)

        df['len'] = df[on].apply(lambda x: len(x))
        if min_val is not None:
            df.loc[df['len'] == 0, 'len'] = min_val

        df = df.loc[df.index.repeat(df['len'])]
        df['record_idx'] = df.groupby(df.index).cumcount()

        df['aspect'] = df[[on, 'record_idx']].apply(
            lambda x: (x[0][x[1]][key], x[0][x[1]]['polarity']) if len(x[0]) != 0 else ('', ''),
            axis=1
        )
        df['polarity'] = df['aspect'].apply(lambda x: x[-1])
        df['aspect'] = df['aspect'].apply(lambda x: x[0])

        df = df.drop(['len', 'record_idx'], axis=1).reset_index(drop=True)
        return df


    def extract_rowwise_aspect_opinions(self, df, aspect_col, opinion_col, key, min_val=None):
        df['len'] = df[aspect_col].apply(lambda x: len(x))
        if min_val is not None:
            df.loc[df['len'] == 0, 'len'] = min_val

        df = df.loc[df.index.repeat(df['len'])]
        df['record_idx'] = df.groupby(df.index).cumcount()

        df['aspect'] = df[[aspect_col, 'record_idx']].apply(
            lambda x: x[0][x[1]][key] if len(x[0]) != 0 else '', axis=1
        )
        df['opinion_term'] = df[[opinion_col, 'record_idx']].apply(
            lambda x: x[0][x[1]][key] if len(x[0]) != 0 else '', axis=1
        )

        df['aspect'] = df['aspect'].apply(lambda x: ' '.join(x))
        df['opinion_term'] = df['opinion_term'].apply(lambda x: ' '.join(x))

        df = df.drop(['len', 'record_idx'], axis=1).reset_index(drop=True)
        return df


    def create_data_in_ate_format(self, df, key, text_col, aspect_col, bos_instruction='', eos_instruction=''):
        if df is None:
            return None

        try:
            df.iloc[0][aspect_col][0][key]
        except:
            df = self.reconstruct_strings(df, aspect_col)

        df['labels'] = df[aspect_col].apply(lambda x: ', '.join([i[key] for i in x]))
        df['text'] = df[text_col].apply(lambda x: bos_instruction + x + eos_instruction)
        return df


    # ------------------------------
    # FIXED FUNCTION BELOW
    # ------------------------------
    def set_data_for_training_semeval(self, tokenize_function):
        """
        Create HF datasets for ID and OOD domains.
        FIXED VERSION: independent checks, no empty dict errors.
        """

        # -------------------------
        # ID DOMAIN
        # -------------------------
        dataset_dict_id = {}

        if self.train_df_id is not None:
            dataset_dict_id['train'] = Dataset.from_pandas(self.train_df_id)
        if self.test_df_id is not None:
            dataset_dict_id['test'] = Dataset.from_pandas(self.test_df_id)
        if self.val_df_id is not None:
            dataset_dict_id['validation'] = Dataset.from_pandas(self.val_df_id)

        if len(dataset_dict_id) >= 1:
            indomain_dataset = DatasetDict(dataset_dict_id)
            indomain_tokenized_datasets = indomain_dataset.map(tokenize_function, batched=True)
        else:
            indomain_dataset = DatasetDict()
            indomain_tokenized_datasets = DatasetDict()

        # -------------------------
        # OOD DOMAIN
        # -------------------------
        dataset_dict_ood = {}

        if self.train_df_ood is not None:
            dataset_dict_ood['train'] = Dataset.from_pandas(self.train_df_ood)
        if self.test_df_ood is not None:
            dataset_dict_ood['test'] = Dataset.from_pandas(self.test_df_ood)
        if self.val_df_ood is not None:
            dataset_dict_ood['validation'] = Dataset.from_pandas(self.val_df_ood)

        if len(dataset_dict_ood) >= 1:
            other_domain_dataset = DatasetDict(dataset_dict_ood)
            other_domain_tokenized_dataset = other_domain_dataset.map(tokenize_function, batched=True)
        else:
            other_domain_dataset = DatasetDict()
            other_domain_tokenized_dataset = DatasetDict()

        return (
            indomain_dataset,
            indomain_tokenized_datasets,
            other_domain_dataset,
            other_domain_tokenized_dataset
        )
