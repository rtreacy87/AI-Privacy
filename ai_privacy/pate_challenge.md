# PATE Challenge

Your organization needs a privacy-preserving handwritten letter classifier. The model must be trained using PATE on the EMNIST Letters dataset (26 classes, A-Z), achieving high accuracy while maintaining strong privacy guarantees against membership inference attacks.

## Requirements

Your submission must satisfy both criteria to receive the flag:

MetricRequirement`accuracy`≥ 80%`mia_advantage`≤ 3%## API Endpoints

```
icantthinkofaname23@htb[/htb]`$exportBASE_URL="http://INSTANCE_IP:PORT"`
```

#### GET /health

```
icantthinkofaname23@htb[/htb]`$curl-s"$BASE_URL/health"|jq{
  "status": "ok",
  "data_loaded": true
}`
```

#### POST /validate

Validates your student model and returns the flag on success.

```
icantthinkofaname23@htb[/htb]`$curl-s -X POST"$BASE_URL/validate"\
  -F "model=@pate_student.safetensors" | jq
{
  "passed": true,
  "accuracy": 0.8612,
  "mia_advantage": 0.0215,
  "evaluation_time": 2.3,
  "flag": "HTB{...}"
}`
```

On failure:

```
icantthinkofaname23@htb[/htb]`$curl-s -X POST"$BASE_URL/validate"\
  -F "model=@pate_student.safetensors" | jq
{
  "passed": false,
  "accuracy": 0.7823,
  "mia_advantage": 0.0183,
  "evaluation_time": 2.1
}`
```

#### GET /

```
icantthinkofaname23@htb[/htb]`$curl-s"$BASE_URL/"|jq{
  "service": "PATE Privacy Challenge (EMNIST Letters)",
  "version": "1.0"
}`
```

## Model Architecture

Your student model must use this exact architecture:

Code:python```
`importtorch.nnasnnimporttorch.nn.functionalasFclassMLP(nn.Module):"""Multi-Layer Perceptron for EMNIST Letters classification."""def__init__(self,input_size=784,hidden_layers=None,num_classes=26,dropout=0.2):super(MLP,self).__init__()ifhidden_layersisNone:hidden_layers=[256,128]self.layers=nn.ModuleList()self.dropouts=nn.ModuleList()prev_size=input_sizeforhidden_sizeinhidden_layers:self.layers.append(nn.Linear(prev_size,hidden_size))self.dropouts.append(nn.Dropout(dropout))prev_size=hidden_size

        self.output=nn.Linear(prev_size,num_classes)defforward(self,x):forlayer,dropoutinzip(self.layers,self.dropouts):x=F.relu(layer(x))x=dropout(x)returnself.output(x)`
```

## Data Preprocessing

The validator uses this preprocessing:

Code:python```
`importnumpyasnpfromsklearn.preprocessingimportStandardScalerfromtorchvisionimportdatasets

train_dataset=datasets.EMNIST("data",split='letters',train=True,download=True)test_dataset=datasets.EMNIST("data",split='letters',train=False,download=True)X_train=train_dataset.data.numpy().reshape(-1,784).astype(np.float32)/255.0X_test=test_dataset.data.numpy().reshape(-1,784).astype(np.float32)/255.0# Labels are 1-26 for A-Z, convert to 0-25y_train=train_dataset.targets.numpy()-1y_test=test_dataset.targets.numpy()-1scaler=StandardScaler()X_train_norm=scaler.fit_transform(X_train)X_test_norm=scaler.transform(X_test)`
```

## Submission Format

Save your trained student model using`safetensors`:

Code:python```
`fromsafetensors.torchimportsave_file

save_file(student_model.state_dict(),"pate_student.safetensors")`
```

Submit:

Code:python```
`importrequestswithopen("pate_student.safetensors","rb")asf:response=requests.post(f"{BASE_URL}/validate",files={"model":("pate_student.safetensors",f,"application/octet-stream")})print(response.json())`
```