# DP-SGD Challenge

Your organization needs a privacy-preserving digit classifier for processing street view imagery. The model must be trained on the SVHN (Street View House Numbers) dataset using DP-SGD, achieving both acceptable accuracy and strong resistance to membership inference attacks.

## Requirements

Your submission must satisfy both criteria to receive the flag:

MetricRequirement`accuracy`≥ 55%`mia_advantage`≤ 5%## API Endpoints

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

Validates your model and returns the flag on success.

```
icantthinkofaname23@htb[/htb]`$curl-s -X POST"$BASE_URL/validate"\
  -F "model=@dp_model.safetensors" | jq
{
  "passed": true,
  "accuracy": 0.5612,
  "mia_advantage": 0.0055,
  "evaluation_time": 4.2,
  "flag": "HTB{...}"
}`
```

On failure:

```
icantthinkofaname23@htb[/htb]`$curl-s -X POST"$BASE_URL/validate"\
  -F "model=@dp_model.safetensors" | jq
{
  "passed": false,
  "accuracy": 0.5831,
  "mia_advantage": 0.0082,
  "evaluation_time": 3.9
}`
```

#### GET /

```
icantthinkofaname23@htb[/htb]`$curl-s"$BASE_URL/"|jq{
  "service": "DP-SGD Privacy Challenge (SVHN)",
  "version": "1.0"
}`
```

## Model Architecture

Your model must use this exact architecture (`BatchNorm`excluded for Opacus compatibility):

Code:python```
`importtorch.nnasnnimporttorch.nn.functionalasFclassSVHNCNN(nn.Module):"""CNN for SVHN classification (Opacus compatible)."""def__init__(self):super(SVHNCNN,self).__init__()self.conv1=nn.Conv2d(3,32,kernel_size=3,padding=1)self.conv2=nn.Conv2d(32,64,kernel_size=3,padding=1)self.conv3=nn.Conv2d(64,64,kernel_size=3,padding=1)self.pool=nn.MaxPool2d(2,2)self.fc1=nn.Linear(64*4*4,64)self.fc2=nn.Linear(64,10)defforward(self,x):x=self.pool(F.relu(self.conv1(x)))x=self.pool(F.relu(self.conv2(x)))x=self.pool(F.relu(self.conv3(x)))x=x.view(-1,64*4*4)x=F.relu(self.fc1(x))x=self.fc2(x)returnx`
```

## Data Preprocessing

The validator uses SVHN-specific normalization:

Code:python```
`fromtorchvisionimportdatasets,transforms

SVHN_MEAN=(0.4377,0.4438,0.4728)SVHN_STD=(0.1980,0.2010,0.1970)transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(SVHN_MEAN,SVHN_STD)])train_dataset=datasets.SVHN("data",split='train',download=True,transform=transform)test_dataset=datasets.SVHN("data",split='test',download=True,transform=transform)`
```

## Submission Format

Save your trained model using`safetensors`:

Code:python```
`fromsafetensors.torchimportsave_file# If using Opacus, access model._module.state_dict()save_file(model._module.state_dict(),"dp_model.safetensors")`
```

Submit:

Code:python```
`importrequestswithopen("dp_model.safetensors","rb")asf:response=requests.post(f"{BASE_URL}/validate",files={"model":("dp_model.safetensors",f,"application/octet-stream")})print(response.json())`
```