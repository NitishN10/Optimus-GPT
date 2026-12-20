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
    context=x[:t+1]
    target=y[t]
    print(f"when input is {context} the target is {target}")