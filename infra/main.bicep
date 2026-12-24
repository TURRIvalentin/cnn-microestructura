// dferrite on Azure: everything in one resource group (ADR 0001, ADR 0002).
//
// Two stages, chosen by `deployApp`:
//   false: identity, registry, storage, Key Vault, monitoring, budget (no app yet);
//          then the owner sets the API key and uploads the model, and the workflow pushes
//          the image.
//   true:  the above plus the Container Apps environment and app.
// Deployed only by .github/workflows/deploy.yml after a what-if, or by the owner.

targetScope = 'resourceGroup'

@description('Azure region.')
param location string = 'eastus2'

@description('Name prefix for resources.')
param prefix string = 'dferrite'

@description('Create the container app (second stage).')
param deployApp bool = false

@description('Image tag in the registry (the git commit SHA).')
param imageTag string = 'none'

@description('Object (principal) id of the deployment identity, allowed to write the demo site.')
param deployPrincipalId string

@description('Monthly budget amount in the billing currency (repository variable BUDGET_AMOUNT).')
@minValue(1)
param budgetAmount int

@description('E-mail for budget and request alerts (from a repository secret).')
@secure()
param alertEmail string

@description('Budget start (yyyy-MM-01); the workflow keeps the existing value on updates.')
param budgetStartDate string

@description('Expose the keyless demo route.')
param demoEnabled bool = true

@description('Optional ingress IP allowlist (Cloudflare lockdown, ADR 0002).')
param ipSecurityRestrictions array = []

var suffix = uniqueString(resourceGroup().id)
var tags = {
  project: 'dferrite'
  managedBy: 'bicep'
}

resource appIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'id-${prefix}-app'
  location: location
  tags: tags
}

module monitoring 'modules/monitoring.bicep' = {
  name: 'monitoring'
  params: {
    location: location
    prefix: prefix
    alertEmail: alertEmail
    tags: tags
  }
}

module registry 'modules/registry.bicep' = {
  name: 'registry'
  params: {
    location: location
    name: 'acr${prefix}${suffix}'
    appPrincipalId: appIdentity.properties.principalId
    appIdentityId: appIdentity.id
    tags: tags
  }
}

module storage 'modules/storage.bicep' = {
  name: 'storage'
  params: {
    location: location
    modelsAccountName: take('stdfm${suffix}', 24)
    webAccountName: take('stdfw${suffix}', 24)
    appPrincipalId: appIdentity.properties.principalId
    appIdentityId: appIdentity.id
    deployPrincipalId: deployPrincipalId
    tags: tags
  }
}

module vault 'modules/keyvault.bicep' = {
  name: 'keyvault'
  params: {
    location: location
    name: 'kv-${prefix}-${take(suffix, 8)}'
    appPrincipalId: appIdentity.properties.principalId
    appIdentityId: appIdentity.id
    tags: tags
  }
}

module budget 'modules/budget.bicep' = {
  name: 'budget'
  params: {
    amount: budgetAmount
    alertEmail: alertEmail
    startDate: budgetStartDate
  }
}

var webEndpoint = storage.outputs.webEndpoint
var demoOrigin = endsWith(webEndpoint, '/') ? take(webEndpoint, length(webEndpoint) - 1) : webEndpoint

module containerApp 'modules/containerapp.bicep' = if (deployApp) {
  name: 'containerapp'
  params: {
    location: location
    prefix: prefix
    tags: tags
    image: '${registry.outputs.loginServer}/dferrite-api:${imageTag}'
    registryServer: registry.outputs.loginServer
    appIdentityId: appIdentity.id
    appIdentityClientId: appIdentity.properties.clientId
    workspaceName: monitoring.outputs.workspaceName
    insightsName: monitoring.outputs.insightsName
    keyVaultUri: vault.outputs.uri
    modelsBlobEndpoint: storage.outputs.modelsBlobEndpoint
    actionGroupId: monitoring.outputs.actionGroupId
    demoOrigin: demoOrigin
    demoEnabled: demoEnabled
    ipSecurityRestrictions: ipSecurityRestrictions
  }
}

output registryName string = registry.outputs.name
output registryServer string = registry.outputs.loginServer
output modelsAccountName string = storage.outputs.modelsAccountName
output webAccountName string = storage.outputs.webAccountName
output demoOrigin string = demoOrigin
output keyVaultName string = vault.outputs.name
output appName string = deployApp ? containerApp!.outputs.name : ''
output appFqdn string = deployApp ? containerApp!.outputs.fqdn : ''
