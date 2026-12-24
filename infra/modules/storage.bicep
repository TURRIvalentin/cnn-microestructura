// Two storage accounts:
// - models: private container "models", Entra ID only (no shared keys, no public blobs);
//   the app identity can read the container, nothing else.
// - web: static website ($web) for the demo page only; enabled and filled by the deploy
//   workflow (data-plane operations), written by the deployment identity.

param location string
param modelsAccountName string
param webAccountName string
param appPrincipalId string

@description('Resource id of the app identity: seeds the role assignment names, so what-if can show them.')
param appIdentityId string
param deployPrincipalId string
param tags object

var blobReaderRoleId = '2a2b9908-6ea1-4ae2-8e65-a410df84e7d1'
var blobContributorRoleId = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'

var commonProperties = {
  minimumTlsVersion: 'TLS1_2'
  supportsHttpsTrafficOnly: true
  allowBlobPublicAccess: false
  allowSharedKeyAccess: false
  defaultToOAuthAuthentication: true
  publicNetworkAccess: 'Enabled'
}

resource models 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: modelsAccountName
  location: location
  tags: tags
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: union(commonProperties, { accessTier: 'Hot' })
}

resource modelsBlob 'Microsoft.Storage/storageAccounts/blobServices@2023-01-01' = {
  parent: models
  name: 'default'
}

resource modelsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: modelsBlob
  name: 'models'
  properties: {
    publicAccess: 'None'
  }
}

resource appRead 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(modelsContainer.id, appIdentityId, blobReaderRoleId)
  scope: modelsContainer
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobReaderRoleId)
    principalId: appPrincipalId
    principalType: 'ServicePrincipal'
  }
}

resource web 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: webAccountName
  location: location
  tags: tags
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: union(commonProperties, { accessTier: 'Hot' })
}

resource deployWrite 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(web.id, deployPrincipalId, blobContributorRoleId)
  scope: web
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobContributorRoleId)
    principalId: deployPrincipalId
    principalType: 'ServicePrincipal'
  }
}

output modelsAccountName string = models.name
output modelsBlobEndpoint string = models.properties.primaryEndpoints.blob
output webAccountName string = web.name
output webEndpoint string = web.properties.primaryEndpoints.web
