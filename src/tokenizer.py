from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

class TreeTokenizer: 
    '''
    A tokenizer object that tokenizes trees given in DIRECT POLISH NOTATION/PREFIX NOTATION/PREORDER TRAVERSAL. 
    '''
    def __init__(self, library):

        # define vocabulary 
        vocabulary = [node["node_name"] for node in library["nodes"].values()]

        # Choose a tokenizer type and pre-tokenizer
        tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(special_tokens=vocabulary)
        data = []
        tokenizer.train(data, trainer)

        # 7. Use the tokenizer
        # wrap the custom tokenizer into a PreTrainedTokenizerFast object
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<UNK>", pad_token="<PAD>", mask_token="<MASK>", bos_token="<START>", eos_token="<STOP>")

        # set special tokens
        self.bos_token = self.tokenizer.bos_token
        self.eos_token = self.tokenizer.eos_token
        self.pad_token = self.tokenizer.pad_token
        self.mask_token = self.tokenizer.mask_token
        self.unk_token = self.tokenizer.unk_token

        # set special token ids
        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id


    def encode(self, text):
        tokens = self.tokenizer.encode(text)
        return tokens

    def decode(self, tokens):
        text = self.tokenizer.decode(tokens)
        return text

    def get_vocab(self):
        vocab = self.tokenizer.get_vocab()
        return vocab
