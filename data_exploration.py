#opening the dataset and reading the text
with open("datasets/Simple_technical_explanations.csv",'r',encoding='utf-8')as file:
    text=file.read()
    #prints the length of characters in the dataset
    print("Length of characters in the Simple_technical_explanations dataset(total characters):",len(text))

    #print first 1000 characters from the dataset
    print("First 1000 characters from the Simple_technical_explanations dataset:")
    print(text[:1000])

    #to verify if the above command has produced 1000 characters or not
    print("characters displayed:",len(text[:1000]))

    #set of all the characters which will occur in this dataset
    all_chars=sorted(list(set(text)))#displays the unique characters in the dataset
    all_chars_size=len(all_chars) #length of all the unique characters in the dataset
    print("count of unique characters in the dataset:",all_chars_size)
    print("unique characters in the dataset:",' '.join(all_chars))

    #string to integer (encoding)
    stoi={}
    for i, ch in enumerate(all_chars):
        stoi[ch]=i
    #integer to string(decoding)
    itos={}
    for i,ch in enumerate(all_chars):
        itos[i]=ch
#encoding and decoding functions
decode=lambda l:''.join([itos[i] for i in l])
encode=lambda s:[stoi[c] for c in s]
#testing these functions
print(encode("hi nitish"))
print(decode(encode("hi nitish")))

#encoding the entire dataset and store it in a torch.tensor
import torch
data=torch.tensor(encode(text))
print(data.shape,data.type)
print(data[:1000]) #prints first 1000 characters of the encoded dataset
print(data[:100])#prints first 100 characters of the encoded dataset

#split the data into train and validation sets
n= int(0.9*len(data))#first 90% of data will be train data ,rest will be validation data
train_data=data[:n]#start to n-1 will be train data
val_data=data[n:]#n to end will be validation data

block_size=8 #chunk set size which will be used to train the model and predict the next chunk
train_data[:block_size+1]#first 9 characters of the train data (8 for input and 1 for output)
print(train_data[:block_size+1])

x=train_data[:block_size]
y=train_data[1:block_size+1]
for t in range(block_size):
    context=x[:t+1] #from x to t+1 chracters will be taken as input to predict the next data
    target=y[t] #the next character will be the target to predict 
    print(f"when input is {context} the target is {target}")

    #how to get input data and what it should predict next.
torch.manual_seed(1337)
batch_size=4 #number of samples in a batch
block_size=8 #chunk size of the input data
def get_batch(split):
    if split=='train':
        data=train_data
    else:
        data=val_data
    #randomly select batch_size number of starting indices for the input data
    ix=torch.randint(len(data)-block_size,(batch_size,))#Generate random starting indices for the input data
    #create input data by taking block_size number of characters from the randomly selected starting indices and stack them together to form a batch of input data and we use python slicing method to get input data.
    x=torch.stack([data[i:i+block_size] for i in ix])#x contains the input tokens
    y=torch.stack([data[i+1:i+block_size+1] for i in ix]) #y contains the correct next tokens which Optimus-GPT should predict for the input tokens in x.
    #The target is exactly one position ahead of the input.
    return x,y

#get a training batch of input and target data and print thier shapes and values
xb, yb=get_batch('train')#get a batch of input data and target data from the train dataset
print("Input data shape:",xb.shape)
print(xb)
print("Target data shape:",yb.shape)
print(yb)
print("---------")

for b in range(batch_size):
    for t in range(block_size):
        context=xb[b, :t+1] #from x to t+1 chracters will be taken as input to predict the next data
        target=yb[b,t] #the next character will be the target to predict
        print(f"When the context is {context} the target is {target}")

#our input to the transformer
print(xb)

import torch
import torch.nn as nn
import torch.nn.functional as f
torch.manual_seed(1337)
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
    #each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table=nn.Embedding(vocab_size,vocab_size)
    #if vocab_size is 5 then its gonna be nn.Embedding(5,5)
    #For each input token, the model retrieves one row containing 5 scores.These scores are called logits.
    def forward(self,idx,targets):
        #idx: Input token IDs (xb) and Targets: Expected next-token IDs (yb).
        #idx and targets are both tensors of shape(batch_size,block_size)
        logits=self.token_embedding_table(idx) #logits shape: (batch_size(B),block_size(T),vocab_size(C))  #B,T,C
        #logits shape: (batch_size,block_size,vocab_size)
        B,T,C=logits.shape
        logits=logits.view(B*T, C) #reshape logits to (batch_size*block_size,vocab_size)
        targets=targets.view(B*T) #reshape targets to (batch_size*block_size)
        return logits

m=BigramLanguageModel(all_chars_size)
out=m(xb,yb)#This passes our input and target batches into the model
print("Output shape:",out.shape)#This prints the shape of the output
