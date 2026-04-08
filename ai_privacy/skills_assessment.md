# Skills Assessment

Train a privacy-preserving Fashion-MNIST classifier that resists membership inference attacks while maintaining utility.

## Requirements

Your submission must satisfy both criteria to receive the flag.

Your defended model must maintain at least 70% test accuracy on Fashion-MNIST. This ensures the privacy defense doesn't sacrifice too much utility.

Your defended model must reduce the MIA advantage by at least 40% compared to the vulnerable baseline. The server runs a standardized membership inference attack against your model and compares its vulnerability to the baseline.

Your model must use the`FashionMNISTCNN`architecture exactly as specified below.

## API Endpoints

Set the base URL environment variable to interact with the challenge server.

```
icantthinkofaname23@htb[/htb]`$exportBASE_URL="http://instance_ip:port"`
```

```
icantthinkofaname23@htb[/htb]`$curl-s"$BASE_URL/health"|jq{
  "status": "ok",
  "model_loaded": true
}`
```

Use`/baseline`to retrieve information about the vulnerable model's MIA vulnerability. This shows the baseline advantage your model needs to improve upon.

```
icantthinkofaname23@htb[/htb]`$curl-s"$BASE_URL/baseline"|jq{
  "baseline_mia_advantage": 0.0895,
  "required_improvement": 0.4,
  "required_test_accuracy": 0.7,
  "description": "The vulnerable baseline model has the MIA advantage shown above. Your defended model must reduce this advantage by at least 40% while maintaining at least 70% test accuracy."
}`
```

You can also query the vulnerable model via`/query`.

```
icantthinkofaname23@htb[/htb]`$curl-s -X POST"$BASE_URL/query"\
    -H "Content-Type: application/json" \
    -d '{"samples": [[0.1, 0.2, ...], ...]}' | jq
{
  "predictions": [3, 7, ...],
  "confidences": [0.92, 0.87, ...]
}`
```

## Dataset and Model

Load Fashion-MNIST with identical normalization to ensure your local samples match the server's preprocessing.

Code:python```
`importtorchimporttorchvisionimporttorchvision.transformsastransforms

transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.2860,),(0.3530,))])train_dataset=torchvision.datasets.FashionMNIST(root='./data',train=True,download=True,transform=transform)test_dataset=torchvision.datasets.FashionMNIST(root='./data',train=False,download=True,transform=transform)`
```

Your defended model must match this architecture exactly to pass validation.

Code:python```
`importtorch.nnasnnclassFashionMNISTCNN(nn.Module):def__init__(self):super(FashionMNISTCNN,self).__init__()self.conv1=nn.Conv2d(1,32,kernel_size=3,padding=1)self.conv2=nn.Conv2d(32,64,kernel_size=3,padding=1)self.conv3=nn.Conv2d(64,64,kernel_size=3,padding=1)self.pool=nn.MaxPool2d(2,2)self.relu=nn.ReLU()self.fc1=nn.Linear(64*3*3,128)self.fc2=nn.Linear(128,10)defforward(self,x):x=self.pool(self.relu(self.conv1(x)))x=self.pool(self.relu(self.conv2(x)))x=self.pool(self.relu(self.conv3(x)))x=x.view(-1,64*3*3)x=self.relu(self.fc1(x))x=self.fc2(x)returnx`
```

## Submission Format

Save your trained model using safetensors format.

Code:python```
`fromsafetensors.torchimportsave_file

model=FashionMNISTCNN()# ... train your model with privacy-preserving techniques ...save_file(model.state_dict(),"defended_model.safetensors")`
```

Submit your defended model to the`/submit`endpoint.

```
icantthinkofaname23@htb[/htb]`$curl-X POST"$BASE_URL/submit"\
    -F "defended_model=@defended_model.safetensors"`
```

Code:json```
`{"valid":true,"message":"Congratulations! Your model successfully resists membership inference attacks!","flag":"HTB{...}","score":81.3,"details":{"test_accuracy":0.7185,"mia_accuracy":0.5082,"mia_advantage":0.0082,"improvement_ratio":0.9078,"baseline_mia_advantage":0.0895}}`
```